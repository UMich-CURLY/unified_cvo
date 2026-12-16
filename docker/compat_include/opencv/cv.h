// Compatibility shim: the OpenCV 1.x C header <opencv/cv.h> was removed in
// OpenCV 4 (Ubuntu 20.04). include/UnifiedCvo/utils/LidarPointType.hpp only
// needs the C++ API, so forward to it.
#pragma once
#include <opencv2/opencv.hpp>
