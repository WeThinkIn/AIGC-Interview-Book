# 1593. 拆分字符串使唯一子字符串的数目最大

[力扣中国站原题](https://leetcode.cn/problems/split-a-string-into-the-max-number-of-unique-substrings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

把字符串切分成互不相同的非空连续片段，最大化片段数量。

## 回溯枚举切点并用剩余长度剪枝

维护当前分段集合，依次尝试下一段的结束位置，遇到重复就跳过。若把剩余每个字符都单独切开也无法超过当前最好值，直接返回。

## 为什么成立

任何合法切法都对应唯一的一串结束位置。重复段不可能在保留已有选择时变成合法，剩余长度又是额外可切段数的上限，因此剪枝不会排除改进答案的分支。

## Python 3 实现

```python
class Solution:
    def maxUniqueSplit(self, s):
        used = set()
        n = len(s)
        best = 0

        def visit(i):
            nonlocal best
            if len(used) + n - i <= best:
                return
            if i == n:
                best = len(used)
                return
            for j in range(i + 1, n + 1):
                part = s[i:j]
                if part not in used:
                    used.add(part)
                    visit(j)
                    used.remove(part)

        visit(0)
        return best
```

时间为 O(n²·2ⁿ) 保守上界，辅助空间为 O(n)。

## 边界与验证

递归返回时要移除刚加入的片段，避免影响其他切法。片段相同只看内容。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
