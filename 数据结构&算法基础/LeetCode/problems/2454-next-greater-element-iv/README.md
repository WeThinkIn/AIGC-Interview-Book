# 2454. 下一个更大元素 IV

[力扣中国站原题](https://leetcode.cn/problems/next-greater-element-iv/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

对每个数组位置求右侧第二个严格更大元素的值，不存在时填负一。

## 两条单调栈分别等待第一次和第二次更大值

第一栈保存还没见过更大值的位置，第二栈保存已经见到一次的位置。新数先结算第二栈中更小的元素，再把第一栈中更小的整段按原顺序移到第二栈。

## 为什么成立

两栈都按数值从底到顶非递增。先结算后转移保证当前数不会在同一下标上被算两次，整段搬运又保持了新栈顺序。每个下标只会入第一栈、转移、出第二栈各一次。

## Python 3 实现

```python
class Solution:
    def secondGreaterElement(self, nums):
        first = []
        second = []
        ans = [-1] * len(nums)
        for i, x in enumerate(nums):
            while second and nums[second[-1]] < x:
                ans[second.pop()] = x
            j = len(first)
            while j and nums[first[j - 1]] < x:
                j -= 1
            if j < len(first):
                second.extend(first[j:])
                del first[j:]
            first.append(i)
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

相等值不满足严格更大，不能出栈。尚未得到第二个更大值的位置保留负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 数组 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
