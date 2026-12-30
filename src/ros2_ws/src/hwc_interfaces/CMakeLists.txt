cmake_minimum_required(VERSION 3.8)
project(hwc_interfaces)
find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ModalityEvidence.msg" "msg/FusionResult.msg" "msg/AudioInjection.msg"
  DEPENDENCIES builtin_interfaces)
ament_package()
