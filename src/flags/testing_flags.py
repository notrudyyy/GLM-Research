from absl import flags

FLAGS = flags.FLAGS

flags.DEFINE_integer("permute_graph_seed", -1, "Seed for graph permutation. if -1, no permutation is done.")