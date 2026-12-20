# 1442. 形成两个异或相等数组的三元组数目

[力扣中国站原题](https://leetcode.cn/problems/count-triplets-that-can-form-two-arrays-of-equal-xor/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

统计将一个连续区间分为左右两个非空部分且两部分异或值相等的三元组数。

## 相同异或前缀按下标和聚合

若长度为 end 的前缀与长度为 i 的前缀异或值相同，则中间所有 end−i−1 个切点均成立。按异或值记录前缀个数及下标和。

## 为什么成立

左右异或相等当且仅当整个区间异或为零。对固定终点求和时，所有候选共有 end−1 这一项，再统一扣除各起点之和即可。

## Python 3 实现

```python
class Solution:
    def countTriplets(self, arr):
        count = {0: 1}
        positions = {0: 0}
        x = ans = 0
        for end, v in enumerate(arr, 1):
            x ^= v
            seen = count.get(x, 0)
            ans += seen * (end - 1) - positions.get(x, 0)
            count[x] = seen + 1
            positions[x] = positions.get(x, 0) + end
        return ans
```

时间为 O(n) 期望，辅助空间为 O(n)。

## 边界与验证

加入异或值为零的空前缀，覆盖从首项开始的区间。只有一个元素的区间会贡献零。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
