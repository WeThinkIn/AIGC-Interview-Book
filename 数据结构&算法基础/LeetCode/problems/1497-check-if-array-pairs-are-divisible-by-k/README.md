# 1497. 检查数组对是否可以被 k 整除

[力扣中国站原题](https://leetcode.cn/problems/check-if-array-pairs-are-divisible-by-k/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

把偶数个整数两两配对，使每对的和都能被 k 整除，判断是否可行。

## 检查互补余数桶的数量

统计每种模 k 余数。不同的互补余数需要数量相等，自身即可互补的桶需要偶数个元素。

## 为什么成立

每个非自补余数的唯一搭档是 k 减去该余数，数量相等即可一一配完。自补桶内任取两个都合法，偶数个即可配尽。

## Python 3 实现

```python
class Solution:
    def canArrange(self, arr, k):
        freq = [0] * k
        for x in arr:
            freq[x % k] += 1
        if freq[0] % 2:
            return False
        if k % 2 == 0 and freq[k // 2] % 2:
            return False
        return all(freq[i] == freq[k - i] for i in range(1, (k + 1) // 2))
```

时间为 O(n+k)，辅助空间为 O(k)。

## 边界与验证

零余数始终自补，k 为偶数时 k 的一半也自补。Python 对正除数取模已能处理负数。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
