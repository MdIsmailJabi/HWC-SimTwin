builtin_interfaces/Time stamp
string modality            # audio | vibration | vision
bool available
float32 f                  # P(wildlife | modality)
float32 quality            # reliability proxy in [0,1]
string[] class_names
float32[] class_scores
string source_type         # public_real | field_real | replayed_real | synthetic
