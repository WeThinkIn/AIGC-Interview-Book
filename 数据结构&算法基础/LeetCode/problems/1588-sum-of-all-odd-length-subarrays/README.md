# 1588. 所有奇数长度子数组的和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-all-odd-length-subarrays/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

计算所有奇数长度连续子数组的元素总和。

## 按每个元素落入奇长区间的次数求和

固定下标 i，左端点有 i+1 种选法，右端点有 n−i 种。两者乘积除以二向上取整就是包含该位置的奇长区间数量。

## 为什么成立

长度为奇数要求左右端点同奇偶。分别从当前位置向两侧扩展时，奇偶性轮流变化。若两侧选项都为奇数，多出的那一对均与当前位置同奇偶，否则恰好各半。

## Python 3 实现

```python
class Solution:
    def sumOddLengthSubarrays(self, arr):
        n = len(arr)
        return sum(x * (((i + 1) * (n - i) + 1) // 2) for i, x in enumerate(arr))
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

长度为一的区间已经计入公式，不要重复添加。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
