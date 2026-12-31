#!/usr/bin/env bats
LOAD_ONLY=1
load ./.init.sh

# NB: startup is not a tool with its own help ; it displays the overview then opens a shell, left at the end of its input
@test "display the overview at startup" {
  run startup < /dev/null
  assert_output --partial 'ready-to-use platform'
  refute_output --partial 'Traceback'
}

