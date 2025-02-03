from absl import flags

FLAGS = flags.FLAGS

# Hardware and system configurations
flags.DEFINE_bool("use_cuda", True, "Use GPU if available.")
flags.DEFINE_integer("seed", 0, "Seed for reproducibility.")

# Logging
flags.DEFINE_string("verbose", "info", "Verbosity of logging.")

# Test-time logging of results
flags.DEFINE_string("log_name", 'default', "Log file name.")
