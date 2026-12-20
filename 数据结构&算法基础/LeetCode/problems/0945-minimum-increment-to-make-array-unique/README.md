# 945. 使数组唯一的最小增量

[力扣中国站原题](https://leetcode.cn/problems/minimum-increment-to-make-array-unique/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

每次可以给一个数加一，求让所有元素互异的最少操作次数。

## 依次安排最小可用整数

从小到大处理各数，每次把当前数放到不小于原值且严格大于上一个结果的最小位置。

## 为什么成立

任意可行结果都可按原值顺序分配递增目标而不增加总成本。当前取最小可用目标，既节省本轮操作，也给后续元素留下最大选择范围。

## Python 3 实现

```python
class Solution:
    def minIncrementForUnique(self, nums):
        nums.sort()
        ans = need = 0
        for v in nums:
            if v < need:
                ans += need - v
            else:
                need = v
            need += 1
        return ans
```

时间为 O(n log n)，辅助空间为 O(n)，含排序临时空间。

## 边界与验证

数值原本有空隙时可直接跳到当前数。题目只给非负数，初始可用值为零。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 计数 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
