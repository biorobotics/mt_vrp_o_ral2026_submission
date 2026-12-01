#include "mt_vrp_o/geometry_utils.h"

// https://stackoverflow.com/questions/849211/shortest-distance-between-a-point-and-a-line-segment
double dist_point_to_line_segment(double x1, double y1, double x2, double y2, double x3, double y3) { // x3,y3 is the point
  double px = x2-x1;
  double py = y2-y1;

  double norm = px*px + py*py;

  if (norm < 1e-6) {
    return sqrt((x3 - x2)*(x3 - x2) + (y3 - y2)*(y3 - y2));
  }

  double u =  ((x3 - x1) * px + (y3 - y1) * py) / norm;

  if (u > 1) {
    u = 1;
  } else if (u < 0) {
    u = 0;
  }

  double x = x1 + u * px;
  double y = y1 + u * py;

  double dx = x - x3;
  double dy = y - y3;

  // Note: If the actual distance does not matter,
  // if you only want to compare what this function
  // returns to other results of this function, you
  // can just return the squared distance instead
  // (i.e. remove the sqrt) to gain a little performance

  double dist = sqrt(dx*dx + dy*dy);

  return dist;
}

// Check if (x3, y3) is on the line segment from (x1, y1) to (x2, y2). Points don't have to be collinear
bool onSegment(double x1, double y1, double x2, double y2, double x3, double y3) {
  return dist_point_to_line_segment(x1, y1, x2, y2, x3, y3) == 0;
}

double lineSegmentsIntersectPercent(double x1i, double y1i, double x1f, double y1f,
                                    double x2i, double y2i, double x2f, double y2f, bool first) {
  double a = x1f - x1i;
  double b = x2i - x2f;
  double c = y1f - y1i;
  double d = y2i - y2f;

  double det = a*d - b*c;

  if (det == 0) {
    // Segments are parallel
    if (first) {
      if (onSegment(x1i, y1i, x1f, y1f, x2i, y2i)) {
        return Vector2d(x2i - x1i, y2i - y1i).norm()/Vector2d(x1f - x1i, y1f - y1i).norm();
      }
      if (onSegment(x1i, y1i, x1f, y1f, x2f, y2f)) {
        return Vector2d(x2f - x1i, y2f - y1i).norm()/Vector2d(x1f - x1i, y1f - y1i).norm();
      }
      if (onSegment(x2i, y2i, x2f, y2f, x1i, y1i)) {
        return 0.;
      }
      if (onSegment(x2i, y2i, x2f, y2f, x1f, y1f)) {
        return 1.;
      }
    } else {
      if (onSegment(x1i, y1i, x1f, y1f, x2i, y2i)) {
        return 0.;
      }
      if (onSegment(x1i, y1i, x1f, y1f, x2f, y2f)) {
        return 1.;
      }
      if (onSegment(x2i, y2i, x2f, y2f, x1i, y1i)) {
        return Vector2d(x1i - x2i, y1i - y2i).norm()/Vector2d(x2f - x2i, y2f - y2i).norm();
      }
      if (onSegment(x2i, y2i, x2f, y2f, x1f, y1f)) {
        return Vector2d(x1f - x2i, y1f - y2i).norm()/Vector2d(x2f - x2i, y2f - y2i).norm();
      }
    }
    return std::numeric_limits<double>::infinity();
  }

  double lx = x2i - x1i;
  double ly = y2i - y1i;

  double t1 = (d*lx - b*ly)/det;
  double t2 = (-c*lx + a*ly)/det;
  if (0 <= t1 && t1 <= 1 && 0 <= t2 && t2 <= 1) {
    return first ? t1 : t2;
  }
  return std::numeric_limits<double>::infinity();
}

bool point_in_rect(double x, double y, \
                   double xir, double yir, double xfr, double yfr) {
  return xir <= x && x <= xfr &&
         yir <= y && y <= yfr;
}

double lineSegmentsIntersect(double x1i, double y1i, double x1f, double y1f,
                             double x2i, double y2i, double x2f, double y2f) {
  double a = x1f - x1i;
  double b = x2i - x2f;
  double c = y1f - y1i;
  double d = y2i - y2f;

  double det = a*d - b*c;

  if (det == 0) {
    // Segments are parallel
    return onSegment(x1i, y1i, x1f, y1f, x2f, y2f) ||
           onSegment(x1i, y1i, x1f, y1f, x2i, y2i) ||
           onSegment(x2i, y2i, x2f, y2f, x1i, y1i) ||
           onSegment(x2i, y2i, x2f, y2f, x1f, y1f);
  }

  double lx = x2i - x1i;
  double ly = y2i - y1i;

  double t1 = (d*lx - b*ly)/det;
  double t2 = (-c*lx + a*ly)/det;
  return 0 <= t1 && t1 <= 1 && 0 <= t2 && t2 <= 1;
}

bool line_segment_intersects_rect(double x1i, double y1i, double x1f, double y1f,
                                  double xir, double yir,
                                  double xfr, double yfr) {
  return point_in_rect(x1i, y1i,
                       xir, yir, xfr, yfr) ||
         point_in_rect(x1f, y1f, \
                       xir, yir, xfr, yfr) ||
         lineSegmentsIntersect(x1i, y1i, x1f, y1f,
                               xir, yir, xir, yfr) ||
         lineSegmentsIntersect(x1i, y1i, x1f, y1f,
                               xir, yfr, xfr, yfr) ||
         lineSegmentsIntersect(x1i, y1i, x1f, y1f,
                               xfr, yfr, xfr, yir) ||
         lineSegmentsIntersect(x1i, y1i, x1f, y1f,
                               xfr, yir, xir, yir);
}

double get_closest_point_percent_on_line_segment(double &percent, double x1, double y1, double x2, double y2, double x3, double y3) {
  double px = x2-x1;
  double py = y2-y1;

  double norm = px*px + py*py;

  if (norm < 1e-6) {
    percent = 1.;
    return sqrt((x3 - x2)*(x3 - x2) + (y3 - y2)*(y3 - y2));
  }

  double u =  ((x3 - x1) * px + (y3 - y1) * py) / norm;

  if (u > 1) {
    u = 1;
  } else if (u < 0) {
    u = 0;
  }
  percent = u;

  double x = x1 + u * px;
  double y = y1 + u * py;

  double dx = x - x3;
  double dy = y - y3;

  // Note: If the actual distance does not matter,
  // if you only want to compare what this function
  // returns to other results of this function, you
  // can just return the squared distance instead
  // (i.e. remove the sqrt) to gain a little performance

  double dist = sqrt(dx*dx + dy*dy);

  return dist;
}

double get_closest_point_on_line_segment(Ref<Vector2d> pt, double x1, double y1, double x2, double y2, double x3, double y3) {
  double px = x2-x1;
  double py = y2-y1;

  double norm = px*px + py*py;

  if (norm < 1e-6) {
    pt(0) = x2;
    pt(1) = y2;
    return sqrt((x3 - x2)*(x3 - x2) + (y3 - y2)*(y3 - y2));
  }

  double u =  ((x3 - x1) * px + (y3 - y1) * py) / norm;

  if (u > 1) {
    u = 1;
  } else if (u < 0) {
    u = 0;
  }

  double x = x1 + u * px;
  double y = y1 + u * py;

  double dx = x - x3;
  double dy = y - y3;

  // Note: If the actual distance does not matter,
  // if you only want to compare what this function
  // returns to other results of this function, you
  // can just return the squared distance instead
  // (i.e. remove the sqrt) to gain a little performance

  double dist = sqrt(dx*dx + dy*dy);

  pt(0) = x;
  pt(1) = y;
  return dist;
}

double min_dist_segment_connecting_line_segments(Ref<Vector2d> min_dist_segment_pt1,
                                                 Ref<Vector2d> min_dist_segment_pt2,
                                                 double x1i, double y1i, double x1f, double y1f,
                                                 double x2i, double y2i, double x2f, double y2f) {

  double percent = lineSegmentsIntersectPercent(x1i, y1i, x1f, y1f, \
                                                x2i, y2i, x2f, y2f, true);
  if (std::isfinite(percent)) {
    min_dist_segment_pt1(0) = (1 - percent)*x1i + percent*x1f;
    min_dist_segment_pt1(1) = (1 - percent)*y1i + percent*y1f;
    min_dist_segment_pt2 = min_dist_segment_pt1;
    return 0.;
  }

  double best_dist = get_closest_point_on_line_segment(min_dist_segment_pt1, x1i, y1i, x1f, y1f, x2i, y2i);
  min_dist_segment_pt2(0) = x2i;
  min_dist_segment_pt2(1) = y2i;

  Vector2d closest_pt;
  double dist = get_closest_point_on_line_segment(closest_pt, x1i, y1i, x1f, y1f, x2f, y2f);
  if (dist < best_dist) {
    best_dist = dist;
    min_dist_segment_pt1 = closest_pt;
    min_dist_segment_pt2(0) = x2f;
    min_dist_segment_pt2(1) = y2f;
  }
  dist = get_closest_point_on_line_segment(closest_pt, x2i, y2i, x2f, y2f, x1i, y1i);
  if (dist < best_dist) {
    best_dist = dist;
    min_dist_segment_pt2 = closest_pt;
    min_dist_segment_pt1(0) = x1i;
    min_dist_segment_pt1(1) = y1i;
  }
  dist = get_closest_point_on_line_segment(closest_pt, x2i, y2i, x2f, y2f, x1f, y1f);
  if (dist < best_dist) {
    best_dist = dist;
    min_dist_segment_pt2 = closest_pt;
    min_dist_segment_pt1(0) = x1f;
    min_dist_segment_pt1(1) = y1f;
  }
  return best_dist;
}
