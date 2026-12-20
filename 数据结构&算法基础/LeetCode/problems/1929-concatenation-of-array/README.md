# 1929. 数组串联

[力扣中国站原题](https://leetcode.cn/problems/concatenation-of-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

把一个数组重复两遍并按顺序连接。

## 直接拼接两份原数组

使用列表拼接生成前后各一份原数组的新列表。

## 为什么成立

列表拼接先按序复制左侧所有项，再按序复制右侧所有项，因此结果位置 i 与 i+n 都等于原下标 i 的值。

## Python 3 实现

```python
class Solution:
    def getConcatenation(self, nums):
        return nums + nums
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

不会改变原数组，重复值也保留原位置。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
