# Injected with -DCMAKE_PROJECT_UnifiedCvo_INCLUDE=... (runs right after
# project()) to build with the Ubuntu 20.04 packages instead of the
# source-built PCL/Ceres of upstream's Docker image:
#  * the top-level CMakeLists.txt reads properties of the Qt5::Core target
#    unconditionally but never calls find_package(Qt5);
#  * it links Ceres::ceres, a target name that Ceres >= 2.0 exports;
#    Ubuntu 20.04 ships Ceres 1.14, whose target is plain "ceres".
find_package(Qt5 COMPONENTS Core REQUIRED)
find_package(Ceres REQUIRED)
if(NOT TARGET Ceres::ceres)
  add_library(Ceres::ceres INTERFACE IMPORTED)
  set_target_properties(Ceres::ceres PROPERTIES INTERFACE_LINK_LIBRARIES ceres)
endif()
#  * include/UnifiedCvo/utils/LidarPointType.hpp includes <opencv/cv.h>,
#    removed in OpenCV 4; docker/compat_include provides a forwarding shim.
include_directories(SYSTEM ${CMAKE_CURRENT_LIST_DIR}/compat_include)
