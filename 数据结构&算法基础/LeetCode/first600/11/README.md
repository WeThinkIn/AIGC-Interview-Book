# 11. 盛最多水的容器

中等 · 算法 · [原题](https://leetcode.cn/problems/container-with-most-water/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../10/README.md) · [下一题](../12/README.md)

两根竖线与横轴围成容器，求所有下标对中能盛水的最大面积。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764027101/) | 65/65 | 22 ms | 98.66% | 29 MB | 83.39% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764167007/) | 65/65 | 0 ms | 100.00% | 61.4 MB | 93.56% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/container-with-most-water/submissions/764167051/) | 65/65 | 1 ms | 99.96% | 75.9 MB | 36.33% |

</div>

## 跳过所有无法抬高短边的位置

从最宽的一对开始，面积等于宽度乘以短边高度。记下当前短边，向内跳过两侧所有高度不超过它的线。

### 为什么成立

余下候选的宽度严格减小。若再使用高度不超过旧短边的端点，面积必然无法超过刚计算的值，因此跳过这些端点不会损失更优解。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

等高端点也可以跳过。只移动较高一侧可能错过更大的组合，例如 [1,8,6,2,5,4,8,3,7]。

### Python 3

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

## C++ 与 Java 的实现细节

以两端较短高度为界，连续跳过所有不高于它的端点。它们能产生的宽度已更小，高度也无法补偿。时间 O(n)，空间 O(1)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
