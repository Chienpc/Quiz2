
#include "Lib.h"


cv::Mat Rotate180(int W, int H)
{
    return (cv::Mat_<double>(2, 3) <<
        -1, 0, W - 1,
        0, -1, H - 1
        );
}

cv::Mat Rotate90Clockwise(int W, int H)
{
    return (cv::Mat_<double>(2, 3) <<
        0, 1, 0,
        -1, 0, H - 1
        );
}

cv::Mat Rotate90CounterClockwise(int W, int H)
{
    return (cv::Mat_<double>(2, 3) <<
        0, -1, W - 1,
        1, 0, 0
        );
}

cv::Mat InvRotate180(int W, int H)
{
    return (cv::Mat_<double>(2, 3) <<
        -1, 0, W - 1,
        0, -1, H - 1
        );
}

cv::Mat InvRotate90Clockwise(int W, int H)
{
    return (cv::Mat_<double>(2, 3) <<
        0, -1, H - 1,
        1, 0, 0
        );
}

cv::Mat InvRotate90CounterClockwise(int W, int H)
{
    return (cv::Mat_<double>(2, 3) <<
        0, 1, 0,
        -1, 0, W - 1
        );
}

cv::Mat ConvertTo8UC1(const cv::Mat& src)
{
    CV_Assert(src.channels() == 1);

    cv::Mat srcFloat;
    src.convertTo(srcFloat, CV_32F);

    double minVal, maxVal;
    cv::minMaxLoc(srcFloat, &minVal, &maxVal);

    cv::Mat dst8;
    if (maxVal > minVal)
    {
        srcFloat.convertTo(
            dst8,
            CV_8UC1,
            255.0 / (maxVal - minVal),
            -minVal * 255.0 / (maxVal - minVal)
        );
    }
    else
    {
        dst8 = cv::Mat::zeros(src.size(), CV_8UC1);
    }

    return dst8;
}

cv::String GetFilePath(const cv::String& path)
{
    if (path.empty())
        return path;

    cv::String p = path;

    // Remove trailing slash or backslash
    while (!p.empty() && (p.back() == '/' || p.back() == '\\'))
        p.pop_back();

    size_t pos = p.find_last_of("/\\");
    return (pos == cv::String::npos) ? p : p.substr(0, pos);
}

cv::String GetFileName(const cv::String& path)
{
    size_t pos = path.find_last_of("/\\");
    return (pos == cv::String::npos) ? path : path.substr(pos + 1);
}

cv::String GetFileStem(const cv::String& path)
{
    cv::String filename = GetFileName(path);
    size_t dot = filename.find_last_of('.');
    return (dot == cv::String::npos) ? filename : filename.substr(0, dot);
}

int GetLastNumericIndex(const cv::String& path)
{
    cv::String stem = GetFileStem(path);

    int i = static_cast<int>(stem.size()) - 1;
    while (i >= 0 && std::isdigit(stem[i]))
        i--;

    if (i == static_cast<int>(stem.size()) - 1)
        return -1;

    return std::stoi(stem.substr(i + 1));
}

auto RotateImage(cv::Mat const& src, cv::Mat& dst, double angle, cv::Mat& rotMat, cv::Mat& inRotMat) -> bool
{
    bool rtn = !src.empty() && abs(angle) > 0.001;

    if (rtn)
    {
        rotMat = cv::getRotationMatrix2D(cv::Point2f(src.cols / 2.0f, src.rows / 2.0f), angle, 1.0);
        cv::warpAffine(src, dst, rotMat, src.size());
        cv::invertAffineTransform(rotMat, inRotMat);
    }
    else
    {
        inRotMat = cv::Mat::zeros(2, 3, CV_64FC1);
        inRotMat.at<double>(0, 0) = 1.0;
        inRotMat.at<double>(1, 1) = 1.0;
        dst = src;
    }

    return rtn;
}

void DrawDoubleArrow(
    cv::Mat& img,
    const cv::Point& p1,
    const cv::Point& p2,
    const cv::Scalar& color,
    int thickness,
    double tipLength,
    double tipAngle
)
{
    // Draw main line
    cv::line(img, p1, p2, color, thickness, cv::LINE_AA);

    auto drawArrowHead = [&](const cv::Point& from, const cv::Point& to)
        {
            double angle = std::atan2(from.y - to.y, from.x - to.x);

            cv::Point pA(
                static_cast<int>(to.x + tipLength * std::cos(angle + tipAngle)),
                static_cast<int>(to.y + tipLength * std::sin(angle + tipAngle))
            );

            cv::Point pB(
                static_cast<int>(to.x + tipLength * std::cos(angle - tipAngle)),
                static_cast<int>(to.y + tipLength * std::sin(angle - tipAngle))
            );

            cv::line(img, to, pA, color, thickness, cv::LINE_AA);
            cv::line(img, to, pB, color, thickness, cv::LINE_AA);
        };

    // Draw arrow heads at both ends
    drawArrowHead(p2, p1);
    drawArrowHead(p1, p2);
}
