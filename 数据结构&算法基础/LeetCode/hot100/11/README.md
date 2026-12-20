# 11. 盛最多水的容器

Hot 100 · 第 5 题 · 双指针

中等 · 算法 · [原题](https://leetcode.cn/problems/container-with-most-water/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../283/README.md) · [下一题](../15/README.md)

两根竖线与横轴围成容器，求所有下标对中能盛水的最大面积。

**数据范围与要求**　有 2 到 100,000 根竖线，高度在 0 到 10,000 之间。宽度是两个下标之差，最大可能面积为 999,990,000。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764027101/) | 65/65 | 22 ms | 98.66% | 29 MB | 83.39% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764229277/) | 65/65 | 37 ms | 97.12% | 29.3 MB | 21.95% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764167007/) | 65/65 | 0 ms | 100.00% | 61.4 MB | 93.56% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764229317/) | 65/65 | 3 ms | 36.78% | 61.4 MB | 93.33% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764167051/) | 65/65 | 1 ms | 99.96% | 75.9 MB | 36.33% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764229375/) | 65/65 | 3 ms | 95.60% | 76 MB | 30.13% |

</div>

## 跳过所有无法抬高短边的位置

从最宽的一对开始，面积等于宽度乘以短边高度。记下当前短边，向内跳过两侧所有高度不超过它的线。

### 手推一例

输入为 `height = [3,9,2,8,4]`。

输出 `16`。

两端的面积是 3×4=12。丢掉左端的 3 后，9 与 4 的面积仍是 12。再丢掉 4，9 与 8 的距离为 2，面积变成 16。剩余任意相邻两柱都达不到它。

### 为什么成立

余下候选的宽度严格减小。若再使用高度不超过旧短边的端点，面积必然无法超过刚计算的值，因此跳过这些端点不会损失更优解。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

等高端点也可以跳过。只移动较高一侧可能错过更大的组合，例如 [1,8,6,2,5,4,8,3,7]。

### 如何选解法

一次比较就能排除一条短边，由此得到线性扫描。若连续多根线都不高于刚丢弃的短边，它们也可以一起跳过。面积受到宽度和较短高度的共同限制，跳过这些位置无需额外数组。

### Python 3 · 基础解

```python
class Solution:
    def maxArea(self, height: list[int]) -> int:
        left, right = 0, len(height) - 1
        best = 0
        while left < right:
            short = min(height[left], height[right])
            best = max(best, short * (right - left))
            # 宽度只会缩小，高度不超过旧短边的候选都可以跳过。
            while left < right and height[left] <= short:
                left += 1
            while left < right and height[right] <= short:
                right -= 1
        return best
```

## Python 3 · 按当前短边逐步缩小区间

固定较短的一端时，向内移动另一端只会缩短宽度，高度也无法超过当前短边。因此每轮计算面积后只舍弃一个较短端点，两端等高时可舍弃任一端。每次循环恰好消除一个位置，时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def maxArea(self, height: list[int]) -> int:
        i, j = 0, len(height) - 1
        best = 0
        while i < j:
            left, right = height[i], height[j]
            width = j - i
            if left <= right:
                area = left * width
                i += 1
            else:
                area = right * width
                j -= 1
            if area > best:
                best = area
        return best
```

## C++ 与 Java 的实现细节

以两端较短高度为界，连续跳过所有不高于它的端点。它们能产生的宽度已更小，高度也无法补偿。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int maxArea(vector<int>& height) {
        int l = 0, r = height.size() - 1, best = 0;
        while (l < r) {
            int h = min(height[l], height[r]);
            best = max(best, h * (r - l));
            while (l < r && height[l] <= h) ++l;
            while (l < r && height[r] <= h) --r;
        }
        return best;
    }
};
```

## C++ · 按当前短边逐步缩小区间

固定较短的一端时，向内移动另一端只会缩短宽度，高度也无法超过当前短边。因此每轮计算面积后只舍弃一个较短端点，两端等高时可舍弃任一端。每次循环恰好消除一个位置，时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int maxArea(vector<int>& height) {
        int i = 0, j = height.size() - 1, area = 0;
        while (i < j) {
            int width = j - i;
            if (height[i] <= height[j])
                area = max(area, width * height[i++]);
            else
                area = max(area, width * height[j--]);
        }
        return area;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int maxArea(int[] height) {
        int l = 0, r = height.length - 1, best = 0;
        while (l < r) {
            int h = Math.min(height[l], height[r]);
            best = Math.max(best, h * (r - l));
            while (l < r && height[l] <= h) ++l;
            while (l < r && height[r] <= h) --r;
        }
        return best;
    }
}
```

## Java · 按当前短边逐步缩小区间

固定较短的一端时，向内移动另一端只会缩短宽度，高度也无法超过当前短边。因此每轮计算面积后只舍弃一个较短端点，两端等高时可舍弃任一端。每次循环恰好消除一个位置，时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int maxArea(int[] height) {
        int i = 0, j = height.length - 1, area = 0;
        while (i < j) {
            int width = j - i;
            if (height[i] <= height[j])
                area = Math.max(area, width * height[i++]);
            else
                area = Math.max(area, width * height[j--]);
        }
        return area;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,276 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 11` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
