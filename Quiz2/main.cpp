#include <opencv2/opencv.hpp>
#include <iostream>
#include "xvtCV/Utils.h"

#include "Lib/Lib.h"
#include "Lib/Inspection.h"

int main()
{

    std::vector<cv::String> imageFiles;
    cv::glob("D:/CongChien/Images/Quiz2/*.tif", imageFiles);

    for (auto path : imageFiles)
    {
        cv::Mat src = cv::imread(path);
        if (!src.empty())
        {
            if (src.channels() != 1)
            {
                cv::cvtColor(src, src, cv::COLOR_BGR2GRAY);
            }
            int imgIdx = GetLastNumericIndex(path);
            int rotIdx = -1;
            
			xvt::Detection detector;
			xvt::DetectionResult result = detector.Inspect(src, imgIdx);

            xvt::CVPen pen;
			pen.mThickness = 4;
            pen.mFontScale = 2;
            if (result.IsOK())
            {
                pen.mColor = cv::Scalar(0, 255, 0);
            }
            else
            {
				pen.mColor = cv::Scalar(0, 0, 255);
            }
			cv::Mat resultImg = src.clone();
            result.DrawResult(resultImg, cv::Point(), pen);

            //Save result image
            cv::String imgPath = GetFilePath(path);
            cv::String name = GetFileStem(path);
            cv::imwrite(imgPath + '/' + name + "_result.png", resultImg);
        }
    }

    return 0;
}
