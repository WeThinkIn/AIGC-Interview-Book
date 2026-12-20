# 1707. 与数组中元素的最大异或值

[力扣中国站原题](https://leetcode.cn/problems/maximum-xor-with-an-element-from-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

每次查询从不超过给定上限的数中选一个，使与查询值的异或尽可能大。

## 在有序数组上二分每个二进制前缀的分界

先排序去重并二分上界。候选区间内已选高位相同，在下一位从零变一的位置做二分，优先保留与查询位相反且非空的一侧。

## 为什么成立

高位的一份权重大于所有低位之和，因此能使当前异或位为一的选择一定优于相反选择。排序后相同前缀形成连续区间，二分始终能完整保留最佳一侧。

## Python 3 实现

```python
from bisect import bisect_right, bisect_left


class Solution:
    def maximizeXor(self, nums, queries):
        data = sorted(set(nums))
        ans = []
        for x, m in queries:
            l, r = 0, bisect_right(data, m)
            if not r:
                ans.append(-1)
                continue
            prefix = 0
            for shift in range(29, -1, -1):
                if r - l == 1:
                    break
                bit = 1 << shift
                mid = bisect_left(data, prefix + bit, l, r)
                if mid == l or (mid < r and not x & bit):
                    prefix += bit
                    l = mid
                else:
                    r = mid
            ans.append(x ^ data[l])
        return ans
```

时间为 O(n log n+qB log(n+1))，B=30，辅助空间为 O(n)，不含输出。

## 边界与验证

上限低于最小值时返回负一。数组中有零也是合法选择，不能与无解混淆。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 字典树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
