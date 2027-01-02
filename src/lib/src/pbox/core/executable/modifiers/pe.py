# -*- coding: UTF-8 -*-
from tinyscript import ensure_str

from ..parsers import *


__all__ = [
    # utils
   "get_pe_data", "valid_names",
    # modifiers
   "add_API_to_IAT", "add_flags", "add_lib_to_IAT", "add_section", "append_to_section",
   "move_entrypoint_to_new_section", "move_entrypoint_to_slack_space", "remove_flags", "set_checksum", "set_flags",
]

_DEAD_CODE_BOUNDS = [64, 256]
_DEAD_CODE_MAX_REPEAT = 16


# --------------------------------------------------- Utils ------------------------------------------------------------
_listify = lambda l: [[int(x, 16) for x in s.split(', ')] for s in l]
def get_pe_data():
    """ Derive other PE-specific data from this of ~/.packing-box/data/pe. """
    from ....helpers.data import get_data
    d = dict(get_data("PE"))  # a copy: the data are cached, and this function is called once per alteration
    d['COMMON_API_IMPORTS'] = [(lib, api) for lib, lst in d.pop('COMMON_DLL_IMPORTS').items() for api in lst]
    for k in ["COMMON_PACKER_SECTION_NAMES", "STANDARD_SECTION_NAMES"]:
        d[k] = valid_names(d[k])
    # add DEADCODE
    d['DEAD_CODE'] = _listify(d["DEAD_CODE"]) # will contain a list of lists of bytes [[0x90], [0x33, 0xC0]]
    return d


convert_flag = lambda f, s: getattr(s.CHARACTERISTICS[f] if isinstance(f, str) else f, "value", f)
valid_names = lambda nl: list(filter(lambda n: len(n) <= 8, map(lambda x: x if isinstance(x, str) else \
                                                                getattr(x, "real_name", getattr(x, "name", "")), nl)))


# ------------------------------------------------- Modifiers ----------------------------------------------------------
def add_API_to_IAT(*args):
    """ Add a function to the IAT. If no function from this library is imported in the binary yet, the library is added
         to the binary.
    
    :param args: either (library, api) or ((library, api), )
    """
    if len(args) == 1:
        lib_name, api = args[0]
    elif len(args) == 2:
        lib_name, api = args
    else:
        raise ValueError("Library and API names shall be provided")
    @supported_parsers("lief")
    def _add_API_to_IAT(parsed, logger):
        from ..parsers.lief.__common__ import lief
        logger.debug(f">> selected API import: {lib_name} - {api}")
        # Some packers create the IAT at runtime. It is sometimes in an empty section, which has offset 0. In this case,
        #  the header is overwritten by the patching operation. So, in this case, we don't patch at all.
        patch_imports = not parsed.iat.has_section or parsed.iat.section.offset != 0
        for library in parsed.imports:
            if library.name.lower() == lib_name.lower():
                logger.debug(">> adding API import...")
                if hasattr(lief.PE.Builder, "config_t"):
                    # LIEF >= 0.17 keeps the original IAT slots of a library in place ; growing its list of entries
                    #  would overflow onto the slots of the next library, hence a new descriptor for the same library
                    #  (allowed by the PE format and the Windows loader)
                    parsed.add_import(library.name).add_entry(api)
                else:
                    library.add_entry(api)
                parsed._build_cfg.update(imports=True, patch_imports=patch_imports)
                return
        add_lib_to_IAT(lib_name)(parsed, logger)
        parsed.get_import(lib_name).add_entry(api)
        parsed._build_cfg.update(imports=True, patch_imports=patch_imports)
    return _add_API_to_IAT


def add_flags(name, flags):
    """ Add the flags of the target section.
    
    :param name:  name of the section to be tampered with
    :param flags: new flags to be applied
    """
    if not isinstance(flags, (list, tuple)):
        flags = [flags]
    flags = tuple(flags)
    @supported_parsers("lief")
    def _add_flags(parsed, logger):
        section = parsed.section(name, original=True)
        for flag in flags:
            section.characteristics |= convert_flag(flag, section)
    return _add_flags


def add_lib_to_IAT(library):
    """ Add a library to the IAT.
    
    :param library: name of the library to be added
    """
    @supported_parsers("lief")
    def _add_lib_to_IAT(parsed, logger):
        logger.debug(">> adding library...")
        # add_library was renamed add_import in LIEF 0.17
        (parsed.add_import if hasattr(parsed._parsed, "add_import") else parsed.add_library)(library)
        parsed._build_cfg['imports'] = True
    return _add_lib_to_IAT


# characteristics of the types of sections, as added by lief.PE.Binary.add_section(section, type) in LIEF <= 0.16 (the
#  types disappeared in LIEF 0.17)
_SECTION_TYPE_FLAGS = {
    'TEXT':       ("CNT_CODE", "MEM_EXECUTE", "MEM_READ"),
    'DATA':       ("CNT_INITIALIZED_DATA", "MEM_READ", "MEM_WRITE"),
    'BSS':        ("CNT_UNINITIALIZED_DATA", "MEM_READ", "MEM_WRITE"),
    'IDATA':      ("CNT_INITIALIZED_DATA", "MEM_READ", "MEM_WRITE"),
    'RESOURCE':   ("CNT_INITIALIZED_DATA", "MEM_READ"),
    'RELOCATION': ("CNT_INITIALIZED_DATA", "MEM_READ", "MEM_DISCARDABLE"),
}


def add_section(name, section_type=None, characteristics=None, data=b""):
    """ Add a section (uses lief.PE.Binary.add_section).
    
    :param name:            name of the new section
    :param section_type:    type of the new section (one of parsed.SECTION_TYPES, e.g. TEXT or DATA) ; it adds the
                             characteristics of this type and accounts for the section in the sizes of code or data of
                             the optional header
    :param characteristics: characteristics of the new section
    :param data:            content of the new section
    :return:                modifier function
    """
    if len(name) > 8:
        raise ValueError("Section name can't be longer than 8 characters")
    @supported_parsers("lief")
    def _add_section(parsed, logger):
        # sec = lief.PE.Section(name=name, content=list(data), characteristics=characteristics)
        # for some reason, the above API raises a warning in LIEF:
        #  **[section name] content size is bigger than section's header size**
        # source: https://github.com/lief-project/LIEF/blob/master/src/PE/Builder.cpp
        from ..parsers.lief.__common__ import lief
        new_section = lief.PE.Section(name=name)
        new_section.content = list(data)
        new_section.characteristics = characteristics or parsed.SECTION_CHARACTERISTICS['MEM_READ'] | \
                                                         parsed.SECTION_CHARACTERISTICS['MEM_EXECUTE']
        if hasattr(lief.PE, "SECTION_TYPES"):  # LIEF <= 0.16: the type is handled by LIEF
            parsed.add_section(new_section, section_type or parsed.SECTION_TYPES['UNKNOWN'])
        else:  # LIEF >= 0.17: add the characteristics of the type and update the sizes of the optional header
            stype = getattr(section_type, "name", section_type) or "UNKNOWN"
            for flag in _SECTION_TYPE_FLAGS.get(stype, ()):
                new_section.characteristics |= int(lief.PE.Section.CHARACTERISTICS[flag])
            section = parsed.add_section(new_section)
            oh = parsed.optional_header
            # the sizes are the sums over the sections of each kind (PE format specification)
            if stype == "TEXT":
                oh.sizeof_code += section.sizeof_raw_data
            elif stype == "BSS":
                oh.sizeof_uninitialized_data += section.virtual_size
            elif stype in _SECTION_TYPE_FLAGS:
                oh.sizeof_initialized_data += section.sizeof_raw_data
        parsed._build_cfg['overlay'] = True
    return _add_section


def append_to_section(name, data):
    """ Append bytes (either raw data or a function run with the target section's available size in the slack space as
         its single parameter) at the end of a section, in the slack space before the next section.
    
    :param name: name of the section to be tampered with
    :param data: data to be appended at the end of the section
    """
    @supported_parsers("lief")
    def _append_to_section(parsed, logger):
        section = parsed.section(name, original=True)
        l, fa = len(section.content), parsed.optional_header.file_alignment
        available_size = max(0, section.virtual_size - l)
        d = list(data(available_size)) if callable(data) else list(data)
        logger.debug(f"section: {section.name} - content: {l} - raw size: {section.size} - virtual size: "
                     f"{section.virtual_size} - file alignment: {fa}")
        if available_size == 0:
            logger.debug(f">> {section.name}: no available space")
        elif len(d) > available_size:
            logger.debug(f">> {section.name}: truncating data ({len(d)} bytes) to {available_size} bytes")
            d = d[:available_size]
        # when section's data and raw size are zero, LIEF fails to append data to the target section, hence in this case
        #  we completely recreate the sections
        if l == section.size == 0:
            # save sections data
            sections, sections_data, l = sorted(list(parsed.sections), key=lambda s: s.virtual_address), [], len(d)
            for s in sections:
                sections_data.append({'name': ensure_str(s.name),
                                      'virtual_address': s.virtual_address,
                                      'char': s.characteristics,
                                      'content': list(d) if s == section else list(s.content),
                                      'size': l + [(fa - l % fa), 0][l % fa == 0] if s == section else s.size,
                                      'virtual_size': s.virtual_size,
                                      'modified': s == section})
            # remove all sections
            for s in sections:
                parsed.remove(s)
            # then recreate them with the updated section
            for sd in sections_data:
                new_section = parsed.add_section(type(section)(content=sd['content'] + [0] * (-len(sd['content']) % fa),
                                                               name=sd['name'], characteristics=sd['char']))
                for k, v in sd.items():
                    if k in ["name", "char", "modified"]:
                        if k == "modified" and v:
                            section = new_section
                        continue
                    setattr(new_section, k, v)
            logger.debug(f"section: {new_section.name} - content: {len(d)} - new raw size: {new_section.size}")
        # classical case where section's data or raw size are not zero ; normally append data to the end of the section
        else:
            section.content = list(section.content) + d
            l += len(d)
            section.size = l + [(fa - l % fa), 0][l % fa == 0]
            logger.debug(f"section: {section.name} - content: {l} - new raw size: {section.size}")
    return _append_to_section


def move_entrypoint_to_new_section(name, section_type=None, characteristics=None, pre_data=b"", post_data=b"",
                                   with_dead_code=True):
    """ Set the entrypoint (EP) to a new section added to the binary that contains code to jump back to the original EP.
        The new section contains *pre_data*, then the code of the new EP, ending with the jump back to the original
         EP, and finally *post_data*. This code leaves the registers, the flags and the stack as they were at the new
         EP, as the code of the original EP may rely on them (e.g. EBX holds the address of the PEB in a PE32).
    
    :param name:            name of the new section
    :param section_type:    type of the new section (TEXT by default, see add_section)
    :param characteristics: characteristics of the new section (readable and executable by default)
    :param pre_data:        data before the code of the new section
    :param post_data:       data after the code of the new section
    :param with_dead_code:  add code that does nothing (see dead_code.txt) before the jump back to the original EP
    """
    _trampoline = lambda oep_or_offset: [0xE9, *list(oep_or_offset.to_bytes(4, "little", signed=oep_or_offset < 0))]
    @supported_parsers("lief")
    def _move_entrypoint_to_new_section(parsed, logger):
        from random import randint, sample
        logger.debug(f">> moving entrypoint to new section: {name}")
        oep = parsed.optional_header.addressof_entrypoint
        x64 = str(parsed.optional_header.magic).endswith("PE32_PLUS")
        w = [0x48] if x64 else []  # REX.W prefix: 64-bit operand size (RSP, RBP)
        # randomly add a stack frame (mostly found in NotPacked binaries)
        #   push ebp / mov ebp, esp  (push rbp / mov rbp, rsp)
        frame = randint(0, 1) == 1
        code = ([0x55] + w + [0x8b, 0xec]) if frame else []
        #   sub esp, 0xc  (sub rsp, 0xc)
        code += w + [0x83, 0xec, 0x0c]
        # add dead code (dummy instructions), between a backup and a restoration of the registers and the flags, as
        #  some of these instructions change registers (e.g. XOR EAX, EAX)
        if with_dead_code:
            dead_code, dcr = get_pe_data()["DEAD_CODE"], _DEAD_CODE_MAX_REPEAT
            # select k random elements from the dead_code list (with random number of repetitions for each element)
            counts = [randint(dcr - (dcr // 2), dcr) for _ in range(len(dead_code))]
            dc = [b for instr in sample(dead_code, k=min(randint(*_DEAD_CODE_BOUNDS), sum(counts)), counts=counts)
                  for b in instr]
            if x64:  # push rax, rcx, rdx, rbx, rbp, rsi, rdi / pushfq ... popfq / pop in reverse order
                save, restore = [0x50, 0x51, 0x52, 0x53, 0x55, 0x56, 0x57, 0x9c], [0x9d, 0x5f, 0x5e, 0x5d, 0x5b, 0x5a,
                                                                                   0x59, 0x58]
            else:    # pushad / pushfd ... popfd / popad
                save, restore = [0x60, 0x9c], [0x9d, 0x61]
            code += save + dc + restore
        # restore the stack: add esp, 0xc (add rsp, 0xc) and pop ebp (pop rbp)
        code += w + [0x83, 0xc4, 0x0c] + ([0x5d] if frame else [])
        stub = list(pre_data) + code
        _characteristics = characteristics or parsed.SECTION_CHARACTERISTICS['MEM_READ'] | \
                                              parsed.SECTION_CHARACTERISTICS['MEM_EXECUTE']
        # create new section (with a placeholder for the jump), then get it as its address is known once added
        add_section(name, section_type or parsed.SECTION_TYPES['TEXT'], _characteristics,
                    stub + _trampoline(0) + list(post_data))(parsed, logger)
        section = parsed.section(name, original=True)
        # jump back to the original EP, relative to the end of the jump instruction
        offset = oep - (section.virtual_address + len(stub) + 5)
        section.content = stub + _trampoline(offset) + list(post_data)
        # update EP
        parsed.optional_header.addressof_entrypoint = section.virtual_address + len(pre_data)
    return _move_entrypoint_to_new_section


def move_entrypoint_to_slack_space(name, pre_data=b"", post_data_source=b""):
    """ Set the entrypoint (EP) to the slack space of the input section with code to jump back to the original EP. """
    @supported_parsers("lief")
    def _move_entrypoint_to_slack_space(parsed, logger):
        if parsed.optional_header.section_alignment % parsed.optional_header.file_alignment != 0:
            raise ValueError("SectionAlignment is not a multiple of FileAlignment (file integrity cannot be assured)")
        section = parsed.get_section(name, original=True)
        address_bytesize = [64, 32]["32" in parsed.path.format] / 8
        oep = parsed.optional_header.addressof_entrypoint + parsed.optional_header.imagebase
        #   push current_entrypoint
        #   ret
        ep_data = [0x68] + list(oep.to_bytes(address_bytesize, 'little')) + [0xc3]
        # other possibility:
        #   mov eax current_entrypoint
        #   jmp eax
        # ep_data = [0xb8] + list(oep.to_bytes(address_bytesize, 'little')) + [0xff, 0xe0]
        d = list(pre_data) + ep_data
        if callable(post_data_source):
            full_data = lambda l: d + list(post_data_source(l - len(d)))
            add_size = section.size - len(section.content)
        else:
            full_data = d + list(post_data_source)
            add_size = len(full_data)
        new_ep = section.virtual_address + len(section.content) + len(pre_data)
        append_to_section(section, full_data)(parsed, logger)
        section.virtual_size += add_size
        parsed.optional_header.addressof_entrypoint = new_ep
    return _move_entrypoint_to_slack_space


def remove_flags(name, flags):
    """ Remove the flags of the target section.
    
    :param name:  name of the section to be tampered with
    :param flags: flags to be removed
    """
    if not isinstance(flags, (list, tuple)):
        flags = [flags]
    flags = tuple(flags)
    @supported_parsers("lief")
    def _remove_flags(parsed, logger):
        section = parsed.section(name, original=True)
        for flag in flags:
            section.characteristics ^= convert_flag(flag, section)
    return _remove_flags


def set_checksum(value=None):
    """ Set the checksum.
    
    :param value: checksum to be set ; if None, the right one is computed once the executable is built
    """
    @supported_parsers("lief")
    def _set_checksum(parsed, logger):
        if value is None:
            parsed._build_cfg['checksum'] = True
        else:
            parsed.optional_header.checksum = value
    return _set_checksum


def set_flags(name, flags):
    """ Set the flags of the target section.
    
    :param name:  name of the section to be set
    :param flags: flags to be removed
    """
    @supported_parsers("lief")
    def _set_flags(parsed, logger):
        section = parsed.section(name, original=True)
        section.characteristics = 0
        add_flags(section, flags)(parsed, logger)
    return _set_flags

