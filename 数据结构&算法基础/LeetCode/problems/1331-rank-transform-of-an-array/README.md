# 1331. 数组序号转换

[力扣中国站原题](https://leetcode.cn/problems/rank-transform-of-an-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

按大小给数组元素从一开始连续编号，相等值共享序号。

## 排序去重值后建立名次表

将去重后的值升序编号，再按原顺序查询映射。

## 为什么成立

每个值的序号等于严格小于它的不同值个数加一，去重排序后的位置正好满足该定义。

## Python 3 实现

```python
class Solution:
    def arrayRankTransform(self, arr):
        ranks = {x: i for i, x in enumerate(sorted(set(arr)), 1)}
        return [ranks[x] for x in arr]
```

时间为 O(n+u log u) 期望，u 为不同值个数，辅助空间为 O(u)，不含输出。

## 边界与验证

空数组返回空列表，重复值不会造成名次跳跃。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
