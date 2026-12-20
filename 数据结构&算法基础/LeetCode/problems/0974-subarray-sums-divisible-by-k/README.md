# 974. 和可被 K 整除的子数组

[力扣中国站原题](https://leetcode.cn/problems/subarray-sums-divisible-by-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

统计数组中元素和能被 k 整除的非空连续子数组个数。

## 按余数统计前缀出现次数

用长度为 k 的数组保存历史前缀和的余数频次，每读一个元素就把相同余数的历史次数累加到答案。

## 为什么成立

两个前缀之差能被 k 整除，等价于它们的余数相同。按右端点扫描，每个起点恰好匹配一次。

## Python 3 实现

```python
class Solution:
    def subarraysDivByK(self, nums, k):
        freq = [0] * k
        freq[0] = 1
        r = ans = 0
        for x in nums:
            r = (r + x) % k
            ans += freq[r]
            freq[r] += 1
        return ans
```

时间为 O(n+k)，辅助空间为 O(k)。

## 边界与验证

预置空前缀余数为零。Python 的正整数取模会把负前缀映射到合法下标。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
