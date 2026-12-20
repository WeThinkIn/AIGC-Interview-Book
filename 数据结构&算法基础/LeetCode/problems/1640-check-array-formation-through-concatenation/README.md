# 1640. 能否连接形成数组

[力扣中国站原题](https://leetcode.cn/problems/check-array-formation-through-concatenation/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

允许改变片段之间的顺序，不能改变片段内部顺序，判断能否拼成指定数组。

## 按片段首值定位唯一匹配

把各个片段首值映射到对应片段。依次读取目标数组，在当前起点选择唯一可能的片段并逐项核对。

## 为什么成立

题中所有数在片段集合内互不重复，首项唯一决定可用片段。若片段内部存在不匹配，换一个片段也无法从该起点拼成目标。

## Python 3 实现

```python
class Solution:
    def canFormArray(self, arr, pieces):
        blocks = {row[0]: row for row in pieces}
        i = 0
        while i < len(arr):
            row = blocks.get(arr[i])
            if row is None:
                return False
            for x in row:
                if i >= len(arr) or arr[i] != x:
                    return False
                i += 1
        return True
```

时间为 O(n) 期望，辅助空间为 O(p)，p 为片段数。

## 边界与验证

目标数组元素也不重复且总长度与片段总长相同，完整扫描成功即说明每段恰好使用一次。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
