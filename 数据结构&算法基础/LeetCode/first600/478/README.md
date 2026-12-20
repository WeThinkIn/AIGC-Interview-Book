# 478. 在圆内随机生成点

中等 · 算法 · [原题](https://leetcode.cn/problems/generate-random-point-in-a-circle/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../477/README.md) · [下一题](../479/README.md)

在给定圆盘中按面积均匀地随机选择一个点，返回它的直角坐标。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/generate-random-point-in-a-circle/submissions/764051581/) | 8/8 | 16 ms | 85.71% | 29.3 MB | 25.27% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 均匀抽取角度与半径的平方

独立生成两个单位区间随机数。第一个映射成整圆角度，第二个开平方后与半径相乘作为到圆心的距离，再做坐标平移。

### 为什么成立

半径为 r 的同心圆所占面积比例是 r²/R²。让距离的平方均匀分布，恰好使落在每个同心圆内的概率等于它的面积比例。角度独立均匀，所有方向对称。

时间复杂度为 `每次 O(1)`，辅助空间为 `O(1)`。

### 边界条件

直接让距离均匀分布会使点偏向圆心。圆心坐标要在极坐标转换完成后再加上。

### Python 3

```python
from random import random
from math import cos, sin, tau, sqrt


class Solution:
    def __init__(self, radius, x_center, y_center):
        self.r = radius
        self.x = x_center
        self.y = y_center

    def randPoint(self):
        angle = random() * tau
        distance = self.r * sqrt(random())
        return [self.x + distance * cos(angle), self.y + distance * sin(angle)]
```

## C++ 与 Java 的实现细节

极角在一周内均匀抽取。圆心距不超过 r 的面积比例与 r 的平方成正比，所以半径应乘均匀随机数的平方根。时间和空间 O(1)。

### C++

```cpp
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
```

### Java

```java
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
```

## 本地复核

Python 3 通过 1 + 46 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
