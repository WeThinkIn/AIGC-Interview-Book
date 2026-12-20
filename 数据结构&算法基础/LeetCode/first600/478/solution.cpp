class Solution {
    double r, x, y;
    mt19937_64 rng{random_device{}()};
    uniform_real_distribution<double> unit{0.0, 1.0};

public:
    Solution(double radius, double x_center, double y_center)
        : r(radius), x(x_center), y(y_center) {}
    vector<double> randPoint() {
        double d = r * sqrt(unit(rng)), a = 2 * acos(-1.0) * unit(rng);
        return {x + d * cos(a), y + d * sin(a)};
    }
};
