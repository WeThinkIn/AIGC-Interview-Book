# 5. 最长回文子串

[中国站原题](https://leetcode.cn/problems/longest-palindromic-substring/) · 多维动态规划 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764030956/)已核对 145/145 个用例。运行时间 28 ms，击败 **98.78%**，内存 19.1 MB，击败 75.43%。 [查看同语言对比](../../官方判题.md)

返回字符串中最长的连续回文子串，若有多个同样长的答案可取其中一个。

## 利用镜像半径跳过已经确认的回文区域

在字符间插入分隔符统一奇偶长度，再用两端互异的哨兵阻止越界。保存最靠右的已知回文段。新中心落在段内时，用镜像中心的半径与距离右边界的较小者作为起始半径。

## 为什么成立

右边界以内的对称部分已经由旧回文保证。镜像半径若完全位于边界内，则下一次比较会失败。否则只需继续检查越过旧右边界的部分。成功扩展的总次数受右边界移动距离限制，失败比较每个中心至多一次。

## Python 3

```python
class Solution:
    def longestPalindrome(self, s):
        # 题面只有字母和数字，哨兵与这些字符互不相同。
        text = "^#" + "#".join(s) + "#$"
        radii = [0] * len(text)
        center = right = best = start = 0
        for i in range(1, len(text) - 1):
            if i < right:
                radii[i] = min(right - i, radii[2 * center - i])
            while text[i - radii[i] - 1] == text[i + radii[i] + 1]:
                radii[i] += 1
            if i + radii[i] > right:
                center, right = i, i + radii[i]
            if radii[i] > best:
                best = radii[i]
                start = (i - best) // 2
        return s[start : start + best]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

变换串的半径等于原串的回文长度，起点为 (中心−半径) 整除 2。分隔符和哨兵必须与输入字母表互斥。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 最小路径和](../0064-minimum-path-sum/README.md) · [下一题 · 最长公共子序列](../1143-longest-common-subsequence/README.md)
