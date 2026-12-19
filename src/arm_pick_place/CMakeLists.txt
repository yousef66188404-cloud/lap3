cmake_minimum_required(VERSION 3.8)
project(arm_pick_place)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)

# Custom action -> arm_pick_place/action/PickAndPlace
rosidl_generate_interfaces(${PROJECT_NAME}
  "action/PickAndPlace.action"
  DEPENDENCIES geometry_msgs
)

install(DIRECTORY launch urdf config worlds
  DESTINATION share/${PROJECT_NAME})

install(PROGRAMS
  scripts/pick_and_place_server.py
  scripts/servo_bridge.py
  DESTINATION lib/${PROJECT_NAME})

# kinematics module sits next to the server so `import arm_kinematics` works
install(FILES scripts/arm_kinematics.py
  DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_kinematics test/test_kinematics.py)
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
