# 1177. 构建回文串检测

[力扣中国站原题](https://leetcode.cn/problems/can-make-palindrome-from-substring/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

每次可以重排指定子串，并替换至多 k 个字符，判断能否构成回文。

## 用前缀奇偶位掩码统计需要替换的字符数

记录每个前缀各字母出现次数的奇偶性。区间两端掩码异或，置位数就是区间内奇数次字母的数量。

## 为什么成立

回文最多允许一个字母出现奇数次，替换一次至多消掉两个奇数频次。把两个这样的字母配成一对，改动其中一个就恰好消去两个，所需次数是奇数频次个数整除二。

## Python 3 实现

```python
class Solution:
    def canMakePaliQueries(self, s, queries):
        masks = [0]
        p = 0
        for c in s:
            p ^= 1 << (ord(c) - 97)
            masks.append(p)
        return [(masks[r + 1] ^ masks[l]).bit_count() // 2 <= k for l, r, k in queries]
```

时间为 O(n+q)，字母表固定，辅助空间为 O(n)，不含输出。

## 边界与验证

各次查询互相独立。右端是闭区间，使用 r+1 对应的前缀。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
