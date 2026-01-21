#pragma once
#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/highgui.hpp>
#include <cmath>

cv::Mat Rotate180(int W, int H);

cv::Mat Rotate90Clockwise(int W, int H);

cv::Mat Rotate90CounterClockwise(int W, int H);

cv::Mat InvRotate180(int W, int H);

cv::Mat InvRotate90Clockwise(int W, int H);

cv::Mat InvRotate90CounterClockwise(int W, int H);

cv::Mat ConvertTo8UC1(const cv::Mat& src);

cv::String GetFilePath(const cv::String& path);

cv::String GetFileName(const cv::String& path);

cv::String GetFileStem(const cv::String& path);

int GetLastNumericIndex(const cv::String& path);

auto RotateImage(cv::Mat const& src, cv::Mat& dst, double angle, cv::Mat& rotMat, cv::Mat& inRotMat) -> bool;

void DrawDoubleArrow(
    cv::Mat& img,
    const cv::Point& p1,
    const cv::Point& p2,
    const cv::Scalar& color,
    int thickness = 2,
    double tipLength = 15.0,          // arrow head length (pixels)
    double tipAngle = CV_PI / 6       // arrow head angle (30 degrees)
);