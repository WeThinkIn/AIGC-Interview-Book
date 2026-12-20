# 3474. 字典序最小的生成字符串

[力扣中国站原题](https://leetcode.cn/problems/lexicographically-smallest-generated-string/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3401-3500.md)

按每个窗口必须匹配或必须不匹配的约束，生成字典序最小的目标串。

## 用 KMP 状态判断后缀是否可行，再逐位取最小字符

先写入全部必须匹配的窗口，出现冲突就无解。用 KMP 的前缀匹配长度描述当前状态，逆序计算从每个位置和状态能否完成剩余约束，再按字典序尝试下一个字符。

## 为什么成立

完成一次完整匹配时恰好确定以该位置结束的窗口，随后按最长真前后缀继续处理重叠匹配。可行表保证每次选择都能完成后缀，所以每一位都能取所有合法答案中最小的字符。

## Python 3 实现

```python
class Solution:
    def generateString(self, str1, str2):
        m = len(str2)
        n = len(str1) + m - 1
        forced = [None] * n
        for i, flag in enumerate(str1):
            if flag == "T":
                for j, c in enumerate(str2, i):
                    if forced[j] not in (None, c):
                        return ""
                    forced[j] = c
        pi = [0] * m
        for i in range(1, m):
            j = pi[i - 1]
            while j and str2[j] != str2[i]:
                j = pi[j - 1]
            pi[i] = j + (str2[i] == str2[j])
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        go = {}
        for c in alphabet:
            row = []
            for j, t in enumerate(str2):
                row.append(j + 1 if t == c else row[pi[j - 1]] if j else 0)
            go[c] = row
        can_reset = all(any(row[j] == 0 for row in go.values()) for j in range(m))
        full = bytes([1]) * m + b"\0"
        ok = [full] * (n + 1)
        for i in range(n - 1, -1, -1):
            future = ok[i + 1]
            if i >= m - 1 and str1[i - m + 1] == "T":
                if not future[pi[-1]]:
                    return ""
                ok[i] = bytes(m - 1) + b"\1\0"
            elif forced[i] is not None:
                ok[i] = bytes(future[j] for j in go[forced[i]]) + b"\0"
            elif not future[0] or not can_reset:
                ok[i] = (
                    bytes(any(future[go[c][j]] for c in alphabet) for j in range(m))
                    + b"\0"
                )
        if not ok[0][0]:
            return ""
        word = []
        state = 0
        for i, c in enumerate(forced):
            for ch in c or alphabet:
                v = go[ch][state]
                if v == m:
                    if i < m - 1 or str1[i - m + 1] != "T":
                        continue
                    v = pi[-1]
                elif i >= m - 1 and str1[i - m + 1] == "T":
                    continue
                if ok[i + 1][v]:
                    word.append(ch)
                    state = v
                    break
        return "".join(word)
```

时间为 O(26Nm) 上界，辅助空间为 O(Nm)。

## 边界与验证

预先逐一检查每个状态是否都能选一个字母回到零。仅当这项检查通过，当前位置没有固定字符且下一位置允许状态零时，才能跳过整行转移。N 为答案长度，m 为模式长度。

本地通过 3 组公开输入和 948 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 字符串 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
