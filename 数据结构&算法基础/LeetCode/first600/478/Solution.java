class Solution {
    private final double r, x, y;
    public Solution(double radius, double x_center, double y_center) {
        r = radius;
        x = x_center;
        y = y_center;
    }
    public double[] randPoint() {
        var rng = java.util.concurrent.ThreadLocalRandom.current();
        double d = r * Math.sqrt(rng.nextDouble()), a = 2 * Math.PI * rng.nextDouble();
        return new double[] {x + d * Math.cos(a), y + d * Math.sin(a)};
    }
}
