# -*- coding: UTF-8 -*-
import re

from .__common__ import *
from .....helpers.utils import np


__all__ = ["PE"]

_PEID_DB = None  # PEiD signatures database, loaded at first use (see PE.peid_signatures)


_FLAGS = {
    'MEM_DISCARDABLE': "D",
    'MEM_READ':        "R",
    'MEM_SHARED':      "S",
    'MEM_WRITE':       "W",
    'MEM_EXECUTE':     "X",
}
_FLAG_RENAME = {
    'MEM_EXECUTE': "executable",
    'MEM_READ':    "readable",
    'MEM_WRITE':   "writable",
}


def pe_checksum(content):
    """ Compute the checksum of a PE file, given its content with the checksum field set to 0. """
    value = int(np.frombuffer(bytes(content) + bytes(len(content) % 2), dtype="<u2").sum(dtype=np.uint64))
    while value > 0xffff:  # one's complement sum of 16-bit words
        value = (value & 0xffff) + (value >> 16)
    return value + len(content)


def __init_pe():
    _p, _rn = cached_property, lambda sk: _FLAG_RENAME.get(sk, sk).lower().replace("mem_", "").replace("_", "")
    sec_chars = {k: v for k, v in getattr(lief.PE.Section.CHARACTERISTICS, "_member_map_").items()}
    try:  # LIEF <= 0.16
        sec_types = {k: v for k, v in getattr(lief.PE.SECTION_TYPES, "_member_map_").items()}
    except AttributeError:  # LIEF >= 0.17 has no section types anymore ; keep their names for pbox (see
        #                      modifiers.pe.add_section, which turns a type into what LIEF used to derive from it)
        from enum import Enum
        sec_types = {k: v for k, v in Enum("SECTION_TYPES", "TEXT TLS IDATA DATA BSS RESOURCE RELOCATION EXPORT DEBUG "
                                                            "LOAD_CONFIG UNKNOWN")._member_map_.items()}
    is_ = {f'is_{_rn(k)}': _make_property(k) for k in _FLAGS}
    PESection = get_part_class("PESection",
        characteristics="characteristics",
        flags="characteristics",
        flags_str=_p(lambda s: "".join(["", v][getattr(s, f"is_{_rn(k)}")] for k, v in _FLAGS.items())),
        is_code=_p(lambda s: s.flags & 0x20 > 0),  # IMAGE_SCN_CNT_CODE ; IMAGE_SCN_MEM_EXECUTE (0x20000000) not
                                                   #  considered as the flag could be changed at runtime to make the
                                                   #  section executable
        is_data=_p(lambda s: s.flags & 0x40 > 0 or s.flags & 0x80 > 0),  # IMAGE_SCN_CNT_(UN)INITIALIZED_DATA
        raw_data_size="size",
        virtual_size="virtual_size",
        CHARACTERISTICS=sec_chars,
        FLAGS=sec_chars,
        TYPES=sec_types,
        **is_,
    )
    
    class PE(Binary):
        _build_cfg = BuildConfig("checksum", "debug", "dos_stub", "imports", "overlay", "relocations", "resources",
                                 "tls", "patch_imports")
        DATA = ".data"
        TEXT = ".text"
        
        def _get_builder(self):
            # the overlay is not built (it fails when adding a section to the binary) but appended by Binary.build
            if hasattr(lief.PE.Builder, "config_t"):  # LIEF >= 0.17: the operations are set in a configuration
                config = lief.PE.Builder.config_t()
                # LIEF rebuilds these by default, even if unchanged ; this can add a second .rsrc section or lose
                #  resources (e.g. with UPX or NSPack) and crash (debug information), hence only do it on demand
                config.debug = config.resources = False
                for instruction, flag in list(self._build_cfg.items()):
                    # NB: 'patch_imports' has no equivalent anymore ; LIEF keeps the original IAT slots in place, so
                    #      that the references of the code to them remain valid (see modifiers.pe.add_API_to_IAT)
                    if hasattr(config, instruction):
                        setattr(config, instruction, flag)
                    del self._build_cfg[instruction]
                config.overlay = False
                return lief.PE.Builder(self._parsed, config)
            builder = lief.PE.Builder(self._parsed)  # LIEF <= 0.16: one method per operation
            for instruction, flag in list(self._build_cfg.items()):
                getattr(builder, instruction if instruction.startswith("patch") else f"build_{instruction}")(flag)
                del self._build_cfg[instruction]
            builder.build_overlay(False)
            return builder
        
        def build(self):
            checksum = self._build_cfg.pop("checksum", False)  # not an operation of LIEF's builder
            built = super().build()
            if checksum:  # computed on the final file, including its overlay
                with open(str(self.path), 'rb+') as f:
                    content = bytearray(f.read())
                    # e_lfanew + PE signature (4) + file header (20) + offset in the optional header (64)
                    offset = int.from_bytes(content[0x3c:0x40], "little") + 88
                    content[offset:offset+4] = bytes(4)
                    value = pe_checksum(content).to_bytes(4, "little")
                    f.seek(offset)
                    f.write(value)
                built[offset:offset+4] = list(value)
            return built
        
        @property
        def checksum(self):
            return self._parsed.optional_header.checksum
        
        @property
        def data_directories(self):
            class DataDirectory(CustomReprMixin, GetItemMixin):
                __slots__ = ["has_section", "rva", "section", "size", "type"]
                def __init__(self2, dd):
                    for attr in self2.__slots__:
                        setattr(self2, attr, getattr(dd, attr))
            for dd in self._parsed.data_directories:
                yield DataDirectory(dd)
        
        @property
        def entrypoint(self):
            return self._parsed.rva_to_offset(self._parsed.optional_header.addressof_entrypoint)
        
        @property
        def entrypoint_section(self):
            return PESection(self._parsed.section_from_rva(self._parsed.optional_header.addressof_entrypoint), self)
        
        @property
        def iat(self):
            class IAT(CustomReprMixin, GetItemMixin):
                __slots__ = ["entries", "has_section", "rva", "section", "size", "type"]
                def __init__(self2):
                    iat = self._parsed.data_directory(lief.PE.DataDirectory.TYPES.IMPORT_TABLE)
                    for attr in self2.__slots__:
                        if attr == "section":  # None when the table is in no section (e.g. built at runtime)
                            self2.section = PESection(iat.section, self) if iat.has_section else None
                        elif attr == "entries":  # (library, entry) of the imported functions
                            self2.entries = [(dll.name, e) for dll in self._parsed.imports for e in dll.entries]
                        else:
                            setattr(self2, attr, getattr(iat, attr))
            return IAT()
        
        @cached_result
        def peid_signatures(self, ep_only=True):
            """ Names of the PEiD signatures (packers, cryptors, but also compilers) matching the binary. """
            global _PEID_DB
            if _PEID_DB is None:  # loading the signatures database is costly, hence do it only once
                from peid import SignaturesTree
                _PEID_DB = SignaturesTree()
            return _PEID_DB.match(str(self.path), ep_only, False, True) or []

        @property
        def import_entries(self):
            """ Entries of the imported functions, regular (delayed=False) and delay-loaded (delayed=True), with their
                 attributes made available as keys (as LIEF's ImportEntry objects cannot be used with features'
                 expressions). """
            class ImportEntry(CustomReprMixin, GetItemMixin):
                __slots__ = ["delayed", "dll", "hint", "is_ordinal", "name", "ordinal"]
                def __init__(self2, dll, entry, delayed):
                    self2.delayed, self2.dll, self2.is_ordinal = delayed, dll.name, entry.is_ordinal
                    self2.hint, self2.name = entry.hint, entry.name
                    # LIEF only provides the ordinal when importing by ordinal
                    self2.ordinal = entry.ordinal if entry.is_ordinal else None
            for delayed, imports in [(False, self._parsed.imports), (True, self._parsed.delay_imports)]:
                for dll in imports:
                    for entry in dll.entries:
                        yield ImportEntry(dll, entry, delayed)

        @property
        def imported_apis(self):
            return {(dll.name, api.name) for dll in self.imports for api in dll.entries}
        
        @property
        def imported_dlls(self):
            return {dll.name.lower() for dll in self._parsed.imports}
        
        @property
        def imports(self):
            class Import(CustomReprMixin, GetItemMixin):
                __slots__ = ["directory", "entries", "forwarder_chain", "iat_directory", "import_address_table_rva",
                             "import_lookup_table_rva", "name", "timedatestamp"]
                def __init__(self2, lief_import):
                    for attr in self2.__slots__:
                        setattr(self2, attr, getattr(lief_import, attr))
            for imp in self._parsed.imports:
                yield Import(imp)
        
        @property
        def machine(self):
            return self._parsed.header.machine.value
        
        @property
        def paths(self):
            r = []
            for s in self.strings_from_readable_data:
                for p in re.findall(r"[a-zA-Z]:\\(?:[^\\\x00\r\n]+\\)*[^\\\x00\r\n]*", s):
                    r.append(p)
                for p in re.findall(r"(?:[a-zA-Z]\x00:\x00\\(?:[^\x00\\]+\\)*[^\x00\\]*)", s):
                    r.append(p)
            return list(set(r))
        
        @property
        def strings_from_readable_data(self):
            from .....helpers.utils import get_strings
            data = b""
            for s in self._parsed.sections:
                if s.virtual_size == 0 or not s.has_characteristic(lief.PE.Section.CHARACTERISTICS.MEM_READ):
                    continue
                data += bytes(s.content)
            return get_strings(data)
        
        @property
        def portability(self):
            score = 1.
            # architecture
            if self.header.machine not in [lief.PE.Header.MACHINE_TYPES.I386, lief.PE.Header.MACHINE_TYPES.AMD64]:
                score -= .2
            # OS version
            if self.optional_header.major_operating_system_version > 6:
                score -= .1
            # subsystem
            if self.optional_header.subsystem not in [lief.PE.OptionalHeader.SUBSYSTEM.WINDOWS_CUI, \
                                                      lief.PE.OptionalHeader.SUBSYSTEM.WINDOWS_GUI]:
                score -= .1
            # relocations
            if not self.has_relocations or sum(1 for _ in self.relocations) == 0:
                score -= .1
            # suspicious imports
            if len([d for d in self.imports if d.name and (d.name.startswith("C:\\") or \
                                                           d.name.startswith("\\\\") or \
                                                           d.name.lower().endswith(".ocx"))]):
                score -= .1
            # ASLR support
            if lief.PE.OptionalHeader.DLL_CHARACTERISTICS.DYNAMIC_BASE not in self.header.characteristics_list:
                score -= .075
            # DEP support
            if lief.PE.OptionalHeader.DLL_CHARACTERISTICS.NX_COMPAT not in self.header.characteristics_list:
                score -= .075
            # manifest
            if not self.has_resources or not any(r.name == "MANIFEST" for r in self.resources.childs):
                score -= .05
            # privileges
            if "requireAdministrator" in getattr(self.resources_manager, "manifest", ""):
                score -= .05
            # signature
            if not self.has_signatures:
                score -= .05
            # TLS callbacks
            if self.has_tls and self.tls and self.tls.callbacks:
                score -= .05  # potentially risky for Wine/emulation
            # hardcoded paths
            if len(self.paths) > 0:
                score -= .05
            return round(max(0., min(1., score)), 3)
        
        @property
        def resources(self):
            class ResourceDirectory(CustomReprMixin, GetItemMixin):
                __slots__ = ["characteristics", "depth", 'id', "name", "numberof_id_entries", "numberof_name_entries",
                             "time_date_stamp"]
                def __init__(self2, rd):
                    self2.__rd = rd
                    for attr in self2.__slots__:
                        setattr(self2, attr, getattr(rd, attr))
                @property
                def childs(self2):
                    for child in self2.__rd.childs:
                        yield ResourceDirectory(child)
            return ResourceDirectory(self._parsed.resources)
        
        @property
        def size_of_header(self):
            return self._parsed.sizeof_headers
    
    PE.__name__ = "PE"
    PE.SECTION_CHARACTERISTICS = sec_chars
    PE.SECTION_CLASS = PESection
    PE.SECTION_TYPES = sec_types
    return PE
lazy_load_object("PE", __init_pe)

