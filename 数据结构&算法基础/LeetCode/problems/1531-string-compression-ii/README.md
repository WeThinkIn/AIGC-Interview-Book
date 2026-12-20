# 1531. 压缩字符串 II

[力扣中国站原题](https://leetcode.cn/problems/string-compression-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

最多删去 k 个字符，使剩余串的游程编码长度最小，单次出现不写数字。

## 固定第一段的保留字母并枚举段尾

对每个后缀和剩余额度，先尝试删除首字符。若保留它，就逐步向后合并相同字符，扣除之间不同字符的删除费用，再接上剩余后缀的最短编码。

## 为什么成立

第一段若保留 m 个相同字符，总能改为保留前 m 个同字符，把原来保留的更晚副本删掉，结果和删除次数不变。枚举最后一个保留副本便能覆盖最优方案。

## Python 3 实现

```python
from functools import lru_cache


class Solution:
    def getLengthOfOptimalCompression(self, s, k):
        n = len(s)

        @lru_cache(None)
        def cost(i, left):
            if n - i <= left:
                return 0
            best = cost(i + 1, left - 1) if left else n
            count = removed = width = 0
            for j in range(i, n):
                if s[j] == s[i]:
                    count += 1
                    if count in (1, 2, 10, 100):
                        width += 1
                    best = min(best, width + cost(j + 1, left - removed))
                else:
                    removed += 1
                    if removed > left:
                        break
            return best

        return cost(0, k)
```

时间为 O(n²(k+1))，辅助空间为 O(n(k+1))。

## 边界与验证

段长变为一、二、十、一百时编码长度才增加。剩余字符都能删掉时直接返回零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
