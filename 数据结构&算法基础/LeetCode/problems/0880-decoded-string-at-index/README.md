# 880. 索引处的解码字符串

[力扣中国站原题](https://leetcode.cn/problems/decoded-string-at-index/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

给定逐步追加字母或重复已有内容的编码，求展开后第 k 个字母。

## 逆向撤销重复操作并折叠目标下标

正向只计算当前展开长度，第一次覆盖目标就停止。逆序遇到倍数时除回原长，并将目标折回原有的一份；遇到字母时检查它是否处在目标位置。

## 为什么成立

任何重复操作只复制前面的完整字符串，所有副本相同，因此第 k 位等价于在一个副本内按长度取模后的对应位置。字符追加只改变最后一位。

## Python 3 实现

```python
class Solution:
    def decodeAtIndex(self, s, k):
        size = 0
        for i, c in enumerate(s):
            if c.isdigit():
                size *= int(c)
            else:
                size += 1
            if size >= k:
                break
        for j in range(i, -1, -1):
            c = s[j]
            if c.isdigit():
                size //= int(c)
                k = (k - 1) % size + 1
            elif k == size:
                return c
            else:
                size -= 1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题目使用从一开始的下标，先减一取模再加一可以正确处理恰好落在一份末尾的情况。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
