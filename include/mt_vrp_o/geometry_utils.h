#pragma once
#include <Eigen/Dense>
using namespace Eigen;

// https://stackoverflow.com/questions/849211/shortest-distance-between-a-point-and-a-line-segment
double dist_point_to_line_segment(double x1, double y1, double x2, double y2, double x3, double y3); // x3,y3 is the point

// Check if (x3, y3) is on the line segment from (x1, y1) to (x2, y2). Points don't have to be collinear
bool onSegment(double x1, double y1, double x2, double y2, double x3, double y3);

double lineSegmentsIntersectPercent(double x1i, double y1i, double x1f, double y1f,
                                    double x2i, double y2i, double x2f, double y2f, bool first);

bool point_in_rect(double x, double y, \
                   double xir, double yir, double xfr, double yfr);

double lineSegmentsIntersect(double x1i, double y1i, double x1f, double y1f,
                             double x2i, double y2i, double x2f, double y2f);

bool line_segment_intersects_rect(double x1i, double y1i, double x1f, double y1f,
                                  double xir, double yir,
                                  double xfr, double yfr);

double get_closest_point_percent_on_line_segment(double &percent, double x1, double y1, double x2, double y2, double x3, double y3);

double get_closest_point_on_line_segment(Ref<Vector2d> pt, double x1, double y1, double x2, double y2, double x3, double y3);

// min_dist_segment_pt1 will always be on the first line segment,
// and min_dist_segment_pt2 will always be on the second line segment
double min_dist_segment_connecting_line_segments(Ref<Vector2d> min_dist_segment_pt1,
                                                 Ref<Vector2d> min_dist_segment_pt2,
                                                 double x1i, double y1i, double x1f, double y1f,
                                                 double x2i, double y2i, double x2f, double y2f);
