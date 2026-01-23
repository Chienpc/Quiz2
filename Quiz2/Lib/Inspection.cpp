#include "Inspection.h"

using namespace xvt;

auto Detection::Inspect(cv::Mat const& img, int idx) -> DetectionResult
{
	DetectionResult result;
    if (!img.empty() && img.channels() == 1 && idx <= 8 && idx >= -1)
    {
		int rotIdx = -1;
        cv::Mat rotImg;
        cv::Mat rotMatrix;
        float minRange, maxRange;

        switch (idx)
        {
        case 1: result.mRoi = mRoi1; minRange = mMinJellyRollDistance1; maxRange = mMaxJellyRollDistance1; break;
		case 2: result.mRoi = mRoi2; minRange = mMinJellyRollDistance2; maxRange = mMaxJellyRollDistance2; break;
        case 3: rotIdx = cv::ROTATE_180; result.mRoi = mRoi3; rotMatrix = Rotate180(mRoi3.width, mRoi3.height); minRange = mMinJellyRollDistance3; maxRange = mMaxJellyRollDistance3; break;
        case 4: rotIdx = cv::ROTATE_180; result.mRoi = mRoi4; rotMatrix = Rotate180(mRoi4.width, mRoi4.height); minRange = mMinJellyRollDistance4; maxRange = mMaxJellyRollDistance4; break;
        case 5: rotIdx = cv::ROTATE_90_CLOCKWISE; result.mRoi = mRoi5; rotMatrix = Rotate90Clockwise(mRoi5.width, mRoi5.height); minRange = mMinJellyRollDistance5; maxRange = mMaxJellyRollDistance5; break;
        case 6: rotIdx = cv::ROTATE_90_CLOCKWISE; result.mRoi = mRoi6; rotMatrix = Rotate90Clockwise(mRoi6.width, mRoi6.height); minRange = mMinJellyRollDistance6; maxRange = mMaxJellyRollDistance6; break;
        case 7: rotIdx = cv::ROTATE_90_COUNTERCLOCKWISE; result.mRoi = mRoi7; rotMatrix = Rotate90CounterClockwise(mRoi7.width, mRoi7.height); minRange = mMinJellyRollDistance7; maxRange = mMaxJellyRollDistance7; break;
        case 8: rotIdx = cv::ROTATE_90_COUNTERCLOCKWISE; result.mRoi = mRoi8; rotMatrix = Rotate90CounterClockwise(mRoi8.width, mRoi8.height); minRange = mMinJellyRollDistance8; maxRange = mMaxJellyRollDistance8; break;
        }

        result.mMinMaxRangeVec.push_back(minRange);
        result.mMinMaxRangeVec.push_back(maxRange);

        if (!result.mRoi.empty())
        {
			cv::Mat roiImg = img(result.mRoi);
            if (rotIdx != -1)
            {
                cv::rotate(roiImg, rotImg, rotIdx);
            }
            else
            {
                rotImg = roiImg.clone();
            }
            cv::Mat blurImg;
            cv::GaussianBlur(rotImg, blurImg, cv::Size(5, 5), 1);

            cv::Mat sobelY;
            cv::Sobel(blurImg, sobelY, CV_32FC1, 0, 1);

            cv::Mat posSobelY, negSobelY;
            cv::threshold(sobelY, posSobelY, 0.0, 0.0, cv::THRESH_TOZERO);
            cv::threshold(sobelY, negSobelY, 0.0, 0.0, cv::THRESH_TRUNC);

			auto outerLinePos = InspectOuterLine(negSobelY);

            if (outerLinePos != -1)
            {
                auto innerLinePos = InspectInnerLine(posSobelY, outerLinePos);
                if (innerLinePos != -1)
                {
                    int offset = 10;
					cv::Rect innerRoi = xvt::CreateROI(0, innerLinePos + offset, blurImg.cols, blurImg.rows - (innerLinePos + offset), blurImg.size());
                    result.mInnerJellyRollPoints = InspectInnerJellyRoll(blurImg(innerRoi), innerRoi.tl());

                    if (!result.mInnerJellyRollPoints.empty())
                    {
						result.mMinDistance = INT_MAX;
						result.mMaxDistance = INT_MIN;
						result.mAvgDistance = 0;
						int count = 0;
                        for (size_t i = 1; i < result.mInnerJellyRollPoints.size(); ++i)
                        {
                            int distance = result.mInnerJellyRollPoints[i].y - innerLinePos;
                            if (distance < result.mMinDistance)
                            {
								result.mMinDistance = distance;
                            }
                            if (distance > result.mMaxDistance)
                            {
                                result.mMaxDistance = distance;
                            }
							result.mAvgDistance += distance;
							++count;
                        }

                        if (count > 0)
                        {
							result.mAvgDistance /= count;
							result.mMinDistance_mm = result.mMinDistance * mPixelSize;
							result.mMaxDistance_mm = result.mMaxDistance * mPixelSize;
							result.mAvgDistance_mm = result.mAvgDistance * mPixelSize;
                            if (result.mMinDistance_mm >= minRange && result.mMaxDistance_mm <= maxRange)
                            {
                                result.SetResult(xvt::EResult::OK);
                            }
                            else
                            {
								result.SetResult(xvt::EResult::NG);
                            }
                        }
                        else
                        {
							result.SetResult(xvt::EResult::ER);
							result.CombineMsg("No valid jelly roll distance found.");
                        }
                        
						// Inner and Outer line points
                        result.mOuterLinePoints.push_back(cv::Point(0, outerLinePos));
                        result.mOuterLinePoints.push_back(cv::Point(blurImg.cols - 1, outerLinePos));
                        result.mInnerLinePoints.push_back(cv::Point(0, innerLinePos));
                        result.mInnerLinePoints.push_back(cv::Point(blurImg.cols - 1, innerLinePos));

						// Arrow points
                        result.mArrowPoints.push_back(cv::Point((blurImg.cols - 1) / 2, innerLinePos));
						result.mArrowPoints.push_back(cv::Point((blurImg.cols - 1) / 2, innerLinePos + result.mAvgDistance));

                        // Transform back to original image coordinate
                        if (!rotMatrix.empty())
                        {
                            result.mOuterLinePoints = xvt::Transform(result.mOuterLinePoints, rotMatrix);
                            result.mInnerLinePoints = xvt::Transform(result.mInnerLinePoints, rotMatrix);
                            result.mArrowPoints = xvt::Transform(result.mArrowPoints, rotMatrix);

                            result.mInnerJellyRollPoints = xvt::Transform(result.mInnerJellyRollPoints, rotMatrix);
                        }

#ifdef _DEBUG
                        cv::Mat drawImg = img.clone();
                        xvt::DrawPoints(drawImg, result.mInnerJellyRollPoints, cv::Scalar(0, 0, 255), result.mRoi.tl());
#endif // _DEBUG
                    }
                    else
                    {
                        result.SetResult(xvt::EResult::ER);
						result.CombineMsg("Inner jelly roll not found.");
                    }
                }
                else
                {
                    result.SetResult(xvt::EResult::ER);
                    result.CombineMsg("Bottom line not found.");
                }
            }
            else
            {
				result.SetResult(xvt::EResult::ER);
				result.CombineMsg("Top line not found.");
            }

            return result;
        }
        
    }
    else
    {
        result.SetResult(xvt::EResult::ER);
		result.CombineMsg("Input image is empty or invalid index.");
    }

}

int FindFirstLinePosition(cv::Mat const& grayImg, int prominence, int distance)
{
	int result = -1;
    if (!grayImg.empty())
    {
        cv::Mat reduImg;
        cv::reduce(grayImg, reduImg, 1, cv::REDUCE_AVG, CV_8UC1);
        VecFloat data = reduImg;
        FindPeaks findPeaks = FindPeaks(PeakType::Peak, PeakFindingMethod::Prominence);
        findPeaks.Process(data);
        std::vector<Peak> peaks = findPeaks.GetPeakResult(prominence, distance);
        if (!peaks.empty())
        {
			result = peaks[0].index;
        }
    }
	return result;
}

auto Detection::InspectOuterLine(cv::Mat const& img) -> int
{
	int result = -1;
    if (!img.empty())
    {
		cv::Mat grayImg = ConvertTo8UC1(cv::abs(img));   
		result = FindFirstLinePosition(grayImg, mOuterLineProminence, mOuterLineDistance);
        
    }
	return result;
}

auto Detection::InspectInnerLine(cv::Mat const& img, int outerLinePosition) -> int
{
    int result = -1;
    if (!img.empty() && outerLinePosition >= 0)
    {
		cv::Mat grayImg = ConvertTo8UC1(img);
		int tmp = FindFirstLinePosition(grayImg.rowRange(outerLinePosition + 1, grayImg.rows), mInnerLineProminence, mInnerLineDistance);
        if (tmp != -1)
        {
            result = tmp + outerLinePosition;
        }
    }
    return result;
}

auto Detection::InspectInnerJellyRoll(cv::Mat const& img, cv::Point offset) -> VecPoint
{
    VecPoint result;

    if (!img.empty())
    {
        cv::Mat grayImg = ConvertTo8UC1(img);
        cv::Mat thsImg;
        cv::threshold(~grayImg, thsImg, 0, 255, cv::THRESH_OTSU);

		cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7));
        cv::Mat morImg;
		cv::morphologyEx(thsImg, morImg, cv::MORPH_CLOSE, kernel);

		VecVecPoint contours;
        cv::findContours(morImg, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
		VecPoint jellyRollContour;
        for (auto contour : contours)
        {
			cv::Rect bRect = cv::boundingRect(contour);
            if (bRect.br().y == morImg.rows)
            {
				jellyRollContour.insert(jellyRollContour.end(), contour.begin(), contour.end());
            }
        }

        if (!jellyRollContour.empty())
        {
            VecInt tmpResult(img.cols, img.cols - 1);
            for (auto point : jellyRollContour)
            {
                if (tmpResult[point.x] == img.cols - 1 || point.y < tmpResult[point.x])
                {
					tmpResult[point.x] = point.y;
                }
            }
            for (int x = 0; x < img.cols; ++x)
            {
				result.push_back(cv::Point(x, tmpResult[x]) + offset);
            }
        }
    }

	return result;
}

void DetectionResult::DrawResult(cv::Mat& img, cv::Point offSetPoint, CVPen pen)
{
    if (!img.empty() && !mRoi.empty())
    {
        // Draw jelly roll points
        if (!mInnerJellyRollPoints.empty())
        {
            xvt::DrawPoints(img, mInnerJellyRollPoints, pen.mColor, mRoi.tl());
        }

        cv::rectangle(img, mRoi, cv::Scalar(255, 255, 0), 3);

        cv::Mat drawImg = img(mRoi);
        // Draw outer line
        if (mOuterLinePoints.size() == 2)
        {
            cv::line(drawImg, mOuterLinePoints[0], mOuterLinePoints[1], cv::Scalar(255, 0, 0), pen.mThickness, pen.mLineType);
        }
        // Draw inner line
        if (mArrowPoints.size() == 2 && mInnerLinePoints.size() == 2)
        {
            cv::line(drawImg, mInnerLinePoints[0], mInnerLinePoints[1], pen.mColor, pen.mThickness, pen.mLineType);
            DrawDoubleArrow(drawImg
                            , mArrowPoints[0]
                            , mArrowPoints[1]
                            , pen.mColor
                            , pen.mThickness
			);

            cv::putText(img
                , "Min dis: " + xvt::ToString(mMinDistance_mm, 3)
				, cv::Point(mArrowPoints[1].x + 10, mArrowPoints[1].y - 260) + mRoi.tl()
                , pen.mFontFace
                , pen.mFontScale
                , pen.mColor
                , pen.mThickness
			);
            cv::putText(img
                , "Max dis: " + xvt::ToString(mMaxDistance_mm, 3)
				, cv::Point(mArrowPoints[1].x + 10, mArrowPoints[1].y - 200) + mRoi.tl()
                , pen.mFontFace
                , pen.mFontScale
                , pen.mColor
                , pen.mThickness
            );
            cv::putText(img
                , "Avg dis: " + xvt::ToString(mAvgDistance_mm, 3)
				, cv::Point(mArrowPoints[1].x + 10, mArrowPoints[1].y - 140) + mRoi.tl()
                , pen.mFontFace
                , pen.mFontScale
                , pen.mColor
                , pen.mThickness
            );

            if (mMinMaxRangeVec.size() == 2)
            {
                cv::putText(img
					, "Range(px): " + xvt::ToString(mMinMaxRangeVec[0], 3) + " - " + xvt::ToString(mMinMaxRangeVec[1], 3)
                    , cv::Point(mArrowPoints[1].x + 10, mArrowPoints[1].y - 80) + mRoi.tl()
                    , pen.mFontFace
                    , pen.mFontScale
                    , pen.mColor
                    , pen.mThickness
                );
            }
        }

        DrawResultStr(img, "Result", pen, cv::Point(50, 50) + offSetPoint, true);
        
    }
}

