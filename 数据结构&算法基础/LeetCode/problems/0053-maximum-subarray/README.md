# 53. 最大子数组和

[中国站原题](https://leetcode.cn/problems/maximum-subarray/) · 普通数组 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/maximum-subarray/submissions/764027385/)已核对 210/210 个用例。运行时间 22 ms，击败 **98.74%**，内存 30.7 MB，击败 95.69%。 [查看同语言对比](../../官方判题.md)

找出非空连续子数组的最大元素和。

## 只保留以当前位置结尾的最佳和

读到 x 时，要么延长前一段，要么从 x 重新开始。如果上一段的最佳和不大于零，带上它不会使未来结果更好，直接丢掉。

## 为什么成立

所有在当前位置结束的非空区间都来自上述两类。取较大者保留局部最优，再在所有右端点之间取最大值，即为全局最优。

## Python 3

```python
class Solution:
    def maxSubArray(self, nums: list[int]) -> int:
        best = nums[0]
        total = 0
        for value in nums:
            total = value if total <= 0 else total + value
            if total > best:
                best = total
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

用首元素初始化答案。若全是负数，把答案初始化为零就相当于非法选择空区间。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 最小覆盖子串](../0076-minimum-window-substring/README.md) · [下一题 · 合并区间](../0056-merge-intervals/README.md)
