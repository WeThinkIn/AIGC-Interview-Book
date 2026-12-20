# 1365. 有多少小于当前数字的数字

[力扣中国站原题](https://leetcode.cn/problems/how-many-numbers-are-smaller-than-the-current-number/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

为数组中每个数统计严格小于它的元素数量。

## 把频次表原地改成严格前缀计数

用固定范围数组统计频次，按从小到大顺序写回此前所有数的累计个数。

## 为什么成立

写回数值 i 的位置前，累计量只包含比 i 小的所有元素，正好等于需要查询的数量。

## Python 3 实现

```python
class Solution:
    def smallerNumbersThanCurrent(self, nums):
        cnt = [0] * 101
        for x in nums:
            cnt[x] += 1
        total = 0
        for i, k in enumerate(cnt):
            cnt[i], total = total, total + k
        return [cnt[v] for v in nums]
```

时间为 O(n+U)，U=101，辅助空间为 O(U)，不含输出。

## 边界与验证

相等元素不计入答案。数值零的结果一定为零。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数排序 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
