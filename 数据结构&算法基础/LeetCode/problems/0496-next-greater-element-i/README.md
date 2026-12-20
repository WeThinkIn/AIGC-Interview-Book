# 496. 下一个更大元素 I

[力扣中国站原题](https://leetcode.cn/problems/next-greater-element-i/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/next-greater-element-i/submissions/764052398/)已核对 18/18 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 83.18%。 [查看同语言对比](../../官方判题.md)

对查询数组中的每个值，在第二数组中找它右侧第一个比它大的值。

## 递减栈批量确定右侧首个较大值

按顺序扫描第二数组，将尚未找到答案的值保持为递减栈。每遇到较大元素，就为所有比它小的栈顶写入答案。

## 为什么成立

一个值在被弹出前，右侧所有已经扫描的数都无法让它出栈。当前数是第一次足够大的值，因此就是最近的较大元素。

## Python 3 实现

```python
class Solution:
    def nextGreaterElement(self, nums1, nums2):
        nxt = {}
        stack = []
        for x in nums2:
            while stack and stack[-1] < x:
                nxt[stack.pop()] = x
            stack.append(x)
        return [nxt.get(x, -1) for x in nums1]
```

时间为 O(m+n)，辅助空间为 O(n)，n 为第二数组长度。

## 边界与验证

题设第二数组中元素互异，才可将数值本身作为字典键。留在栈中的元素没有答案。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 数组 · 哈希表 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
