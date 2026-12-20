# 1664. 生成平衡数组的方案数

[力扣中国站原题](https://leetcode.cn/problems/ways-to-make-a-fair-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

统计删除一个位置后，剩余数组偶数下标和与奇数下标和相等的选择数。

## 比较删除点左右的交错和

把偶数下标贡献记正，奇数下标贡献记负。先算整串交错和，再在每个候选位置比较原来左右两侧的交错和。

## 为什么成立

删除点左侧的下标奇偶不变，右侧整体左移一格而符号反转，删除后交错和就是原左侧减去原右侧。两侧相等当且仅当结果平衡。

## Python 3 实现

```python
class Solution:
    def waysToMakeFair(self, nums):
        alt = sum(v if i % 2 == 0 else -v for i, v in enumerate(nums))
        left = ans = 0
        for i, x in enumerate(nums):
            v = -x if i % 2 else x
            alt -= v
            ans += left == alt
            left += v
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

删除项本身要在比较前排除。只剩一个待删元素时，删除后两侧都为空，符合条件。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
