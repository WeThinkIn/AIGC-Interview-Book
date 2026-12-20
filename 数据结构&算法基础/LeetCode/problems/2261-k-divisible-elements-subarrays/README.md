# 2261. 含最多 K 个可整除元素的子数组

[力扣中国站原题](https://leetcode.cn/problems/k-divisible-elements-subarrays/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

统计满足条件的不同非空子数组，每段里能被 p 整除的元素不超过 k 个。

## 用前缀树合并相同的连续片段

枚举起点并向右延伸，超过配额就停止。从前缀树根节点按照数字依次走，只有新建一个节点时才让答案加一。

## 为什么成立

每个节点从根出发都有唯一数字序列，相同子数组一定共用同一节点。扩展区间不会减少可整除元素数量，提前停止不遗漏任何合法片段。

## Python 3 实现

```python
class Solution:
    def countDistinct(self, nums, k, p):
        root = {}
        total = 0
        for i in range(len(nums)):
            limit = k
            node = root
            for j in range(i, len(nums)):
                x = nums[j]
                if x % p == 0:
                    limit -= 1
                    if limit < 0:
                        break
                if x not in node:
                    node[x] = {}
                    total += 1
                node = node[x]
        return total
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

即使同一段数字在多个位置出现也只计一次。根节点代表空序列，不计入答案。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字典树 · 数组 · 哈希表 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
