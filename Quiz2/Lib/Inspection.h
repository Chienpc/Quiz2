#pragma once
#include <iostream>
#include <opencv2/opencv.hpp>
#include <vector>
#include "xvtCV/xvtInspection.h"
#include "Lib.h"

#include "xvtCV/Utils.h"
#include "xvtCV/Peak.h"


namespace xvt
{
	class DetectionResult : public InspectionResult
	{
	public:
		void DrawResult(cv::Mat& img, cv::Point offSetPoint = cv::Point(), CVPen pen = CVPen());

	public:
		cv::Rect mRoi;
		VecPoint mOuterLinePoints;
		VecPoint mInnerLinePoints;
		VecPoint mArrowPoints;
		VecInt mMinMaxRangeVec;
		VecPoint mInnerJellyRollPoints;
		int mMinDistance;
		int mMaxDistance;
		int mAvgDistance;
	};

	class Detection {
	public:
		auto Inspect(cv::Mat const& img, int idx) -> DetectionResult;
		auto InspectOuterLine(cv::Mat const& img) -> int;
		auto InspectInnerLine(cv::Mat const& img, int outerLinePosition) -> int;
		auto InspectInnerJellyRoll(cv::Mat const& img, cv::Point offset) -> VecPoint;
	public:
		cv::Rect mRoi1 = cv::Rect(1460, 760, 410, 1140);
		cv::Rect mRoi2 = cv::Rect(500, 700, 700, 1050);
		cv::Rect mRoi3 = cv::Rect(2150, 850, 300, 800);
		cv::Rect mRoi4 = cv::Rect(500, 900, 350, 800);
		cv::Rect mRoi5 = cv::Rect(1300, 750, 700, 300);
		cv::Rect mRoi6 = cv::Rect(1350, 1100, 650, 400);
		cv::Rect mRoi7 = cv::Rect(1200, 750, 600, 300);
		cv::Rect mRoi8 = cv::Rect(1200, 1300, 800, 300);

		int mOuterLineProminence = 50;
		int mOuterLineDistance = 5;
		int mInnerLineProminence = 50;
		int mInnerLineDistance = 5;

		//Valid range for jelly roll distance in pixels
		int mMinJellyRollDistance1 = 350;
		int mMaxJellyRollDistance1 = 460;

		int mMinJellyRollDistance2 = 350;
		int mMaxJellyRollDistance2 = 460;

		int mMinJellyRollDistance3 = 160;
		int mMaxJellyRollDistance3 = 180;

		int mMinJellyRollDistance4 = 120;
		int mMaxJellyRollDistance4 = 240;

		int mMinJellyRollDistance5 = 150;
		int mMaxJellyRollDistance5 = 160;

		int mMinJellyRollDistance6 = 150;
		int mMaxJellyRollDistance6 = 160;

		int mMinJellyRollDistance7 = 120;
		int mMaxJellyRollDistance7 = 240;

		int mMinJellyRollDistance8 = 160;
		int mMaxJellyRollDistance8 = 180;
	};
}

