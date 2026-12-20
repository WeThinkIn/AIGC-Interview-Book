# 1023. 驼峰式匹配

[力扣中国站原题](https://leetcode.cn/problems/camelcase-matching/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

判断每个查询能否通过向模式串任意插入小写英文字母得到。

## 按原序匹配模式并禁止跳过大写字母

逐字读取查询，能匹配下一个模式字符就消耗它，否则要求当前是可以额外插入的小写字母。

## 为什么成立

优先匹配最早可用的小写字符能为后续留下最多位置。大写字母不能额外插入，所以必须当场匹配。

## Python 3 实现

```python
class Solution:
    def camelMatch(self, queries, pattern):
        def matches(q):
            i = 0
            for c in q:
                if i < len(pattern) and c == pattern[i]:
                    i += 1
                elif c.isupper():
                    return False
            return i == len(pattern)

        return [matches(q) for q in queries]
```

时间为 O(S)，S 为查询总长度，辅助空间为 O(1)，不含结果。

## 边界与验证

模式已经读完后仍要检查查询余串是否含有大写字母。

本地通过 3 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字典树 · 数组 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
