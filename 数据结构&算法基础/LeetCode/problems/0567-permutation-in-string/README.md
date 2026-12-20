# 567. 字符串的排列

[力扣中国站原题](https://leetcode.cn/problems/permutation-in-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/permutation-in-string/submissions/764148217/)已核对 111/111 个用例。运行时间 13 ms，击败 **92.50%**，内存 18.9 MB，击败 99.62%。 [查看同语言对比](../../官方判题.md)

判断第二个字符串里是否有一段连续子串恰好是第一个字符串的排列。

## 定长窗口只跟踪仍缺的字符总数

以第一个串的字符频次初始化缺口。右端字符进入窗口时，若原本短缺就把缺口总数减一。窗口超长时移走最左字符，若因此再次短缺就把总数加一。

## 为什么成立

窗口不长于目标且没有任何字符短缺时，每个字符的数量只能与目标完全一致。因此发现缺口为零便可返回。

## Python 3 实现

```python
class Solution:
    def checkInclusion(self, s1, s2):
        n = len(s1)
        if n > len(s2):
            return False
        balance = [0] * 26
        for ch in s1:
            balance[ord(ch) - 97] += 1
        needed = n
        for j, ch in enumerate(s2):
            i = ord(ch) - 97
            needed -= balance[i] > 0
            balance[i] -= 1
            if j >= n:
                i = ord(s2[j - n]) - 97
                balance[i] += 1
                needed += balance[i] > 0
            if needed == 0:
                return True
        return False
```

时间为 O(m+n)，辅助空间为 O(1)。

## 边界与验证

超额字符也要把计数减到负数，移出它时才不会误判为新增短缺。题目限定小写英文字母。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 双指针 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
