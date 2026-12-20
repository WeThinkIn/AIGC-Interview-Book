# 969. 煎饼排序

[力扣中国站原题](https://leetcode.cn/problems/pancake-sorting/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

对一到 n 的排列做有限次前缀翻转，使它升序排列，返回每次翻转的长度。

## 用至多两次前缀翻转把最大数归位

从 n 开始倒序处理。如果当前最大待放数字还未归位，就先把它翻到开头，再翻转整个未排序前缀，把它放到最后。

## 为什么成立

每完成一轮，正确排列的后缀就至少多一个位置。后续操作只触碰更短的前缀，已固定部分不会再改变。翻转次数最多为 2(n−1)。

## Python 3 实现

```python
class Solution:
    def pancakeSort(self, arr):
        moves = []
        for end in range(len(arr), 1, -1):
            pos = arr.index(end)
            if pos == end - 1:
                continue
            if pos:
                arr[: pos + 1] = arr[pos::-1]
                moves.append(pos + 1)
            arr[:end] = arr[end - 1 :: -1]
            moves.append(end)
        return moves
```

时间为 O(n²)，辅助空间为 O(n) 切片缓冲。

## 边界与验证

已经位于前缀末尾时直接跳过。输出的是前缀长度，当前下标加一才是所需长度。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
