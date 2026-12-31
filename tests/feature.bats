#!/usr/bin/env bats
load ./.init.sh

# NO TEST (interactive commands):
# ✗ browse

@test "run tool's help" {
  run_tool_help
}

# ✓ show
@test "show statistics about the target features set" {
  run feature show
  assert_output --partial 'Counts per category'
  assert_output --partial 'Counts per processing time'
  assert_output --partial 'Counts per time complexity'
}

# ✓ select
@test "select and display features from the default features.yaml" {
  run feature select --format PE -q 'keep == "True"'
  assert_output --partial 'description'
  assert_output --partial 'result'
}

# ✓ export
@test "export the default features.yaml to various formats" {
  for FMT in csv html json md tex txt xlsx xml yml; do
    run feature export --output $FMT
    assert_file_exist "features-export.$FMT"
    rm "features-export.$FMT"
  done
}

# ✓ compute
@test "show features of /bin/ls" {
  run feature compute /bin/ls
  assert_output --partial 'Features'
  assert_output --partial 'entropy'
}

# see https://github.com/packing-box/docker-packing-box/issues/203
@test "compute features based on the CFG of /bin/ls" {
  CONF="$HOME/.packing-box/conf/features.yml"
  cp "$CONF" "$CONF.bak"
  cat >> "$CONF" <<'EOF'

test_cfg_nodes:
  description: Number of nodes of the CFG
  result:
    All: len(list(binary['cfg']['acyclic_graph']['nodes']))

test_cfg_average_out_degree:
  description: Average out-degree of the nodes of the CFG
  result:
    All: sum(binary['cfg']['acyclic_graph']['num_neighbors'](node)[0] for node in binary['cfg']['acyclic_graph']['nodes']) / test_cfg_nodes
EOF
  run feature compute /bin/ls
  mv -f "$CONF.bak" "$CONF"
  assert_output --regexp 'test_cfg_nodes: +[1-9]'
  assert_output --regexp 'test_cfg_average_out_degree: +[0-9]+\.[0-9]'
  refute_output --partial 'Bad expression'
}

