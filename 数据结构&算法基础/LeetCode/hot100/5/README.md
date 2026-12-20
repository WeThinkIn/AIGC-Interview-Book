# 5. 最长回文子串

Hot 100 · 第 93 题 · 多维动态规划

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-palindromic-substring/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../64/README.md) · [下一题](../1143/README.md)

找出并返回给定字符串中最长的回文子串。

**数据范围与要求**　字符串长 1 到 1,000，只含英文字母和数字。答案必须是连续片段，有多个同样长的最长回文时可返回任意一个。

Python 3 本次推荐[对照解](variant.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[对照解](alternative.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764030956/) | 145/145 | 28 ms | 98.78% | 19.1 MB | 75.43% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764229119/) | 145/145 | 25 ms | 99.13% | 19 MB | 89.36% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764166881/) | 145/145 | 2 ms | 98.87% | 10.4 MB | 62.42% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764229169/) | 145/145 | 2 ms | 98.89% | 9.1 MB | 92.54% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764166947/) | 145/145 | 6 ms | 95.66% | 43.5 MB | 56.69% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764229224/) | 145/145 | 5 ms | 97.33% | 42.9 MB | 81.82% |

</div>

## 利用镜像半径跳过已经确认的回文区域

在字符间插入分隔符统一奇偶长度，再用两端互异的哨兵阻止越界。保存最靠右的已知回文段。新中心落在段内时，用镜像中心的半径与距离右边界的较小者作为起始半径。

### 手推一例

输入为 `s = "cabbaq"`。

输出 `"abba"`。

以两个 b 之间的间隙为中心，先匹配 bb，再匹配两侧的 a。继续向外的 c 和 q 不同，最长回文停在 abba。只检查单个字符中心会漏掉它。

### 为什么成立

右边界以内的对称部分已经由旧回文保证。镜像半径若完全位于边界内，则下一次比较会失败。否则只需继续检查越过旧右边界的部分。成功扩展的总次数受右边界移动距离限制，失败比较每个中心至多一次。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

变换串的半径等于原串的回文长度，起点为 (中心−半径) 整除 2。分隔符和哨兵必须与输入字母表互斥。

### 如何选解法

中心扩展只需常数辅助空间，把连续相同的字符视为一个中心能减少重复扩展，但交替字符仍可能导致 O(n²) 时间。Manacher 算法利用回文半径避免重复比较，以 O(n) 额外空间保证线性时间。扩展输入字符集时要重查哨兵是否会与正文冲突。

### Python 3 · 基础解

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

## Python 3 · 把一整段相同字符当作中心

先将连续相同字符合成一个中心段，再向左右两端扩展。中心落在同字符段内但偏离段中心的回文，在碰到较近边界时便不能再延伸出该段，因此只需考虑整个段及其对称扩展。最坏时间 O(n²)，除返回的字符串外辅助空间 O(1)，连续重字符较多时可以减少重复扩展。

### Python 3 · 对照解

```python
class Solution:
    def longestPalindrome(self, s):
        start = best = i = 0
        n = len(s)
        while i < n:
            left = i
            i += 1
            while i < n and s[i] == s[left]:
                i += 1
            right = i
            while left and right < n and s[left - 1] == s[right]:
                left -= 1
                right += 1
            if right - left > best:
                start = left
                best = right - left
        return s[start : start + best]
```

## C++ 与 Java 的实现细节

Manacher 算法把偶数位置看作虚拟间隔，奇数位置对应原字符。先复用镜像半径，只比较超出已知右边界的部分。时间 O(n)，辅助空间 O(n)。

### C++ · 基础解

```cpp
class Solution {
public:
    string longestPalindrome(string s) {
        int m = 2 * s.size() + 1, center = 0, right = 0, best = 0, at = 0;
        vector<int> radius(m);
        for (int i = 0; i < m; i++) {
            int r = i < right ? min(right - i, radius[2 * center - i]) : 0;
            while (i - r > 0 && i + r + 1 < m &&
                   ((i - r - 1) % 2 == 0 || s[(i - r - 1) / 2] == s[(i + r + 1) / 2]))
                r++;
            radius[i] = r;
            if (i + r > right) {
                center = i;
                right = i + r;
            }
            if (r > best) {
                best = r;
                at = (i - r) / 2;
            }
        }
        return s.substr(at, best);
    }
};
```

## C++ · 把一整段相同字符当作中心

先将连续相同字符合成一个中心段，再向左右两端扩展。中心落在同字符段内但偏离段中心的回文，在碰到较近边界时便不能再延伸出该段，因此只需考虑整个段及其对称扩展。最坏时间 O(n²)，除返回的字符串外辅助空间 O(1)，连续重字符较多时可以减少重复扩展。

### C++ · 对照解

```cpp
class Solution {
public:
    string longestPalindrome(string s) {
        int n = s.size(), start = 0, best = 0;
        for (int i = 0; i < n;) {
            int left = i++;
            while (i < n && s[left] == s[i])
                ++i;
            int right = i;
            while (left > 0 && right < n && s[left - 1] == s[right]) {
                --left;
                ++right;
            }
            if (right - left > best) {
                start = left;
                best = right - left;
            }
        }
        return s.substr(start, best);
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public String longestPalindrome(String s) {
        int m = 2 * s.length() + 1, center = 0, right = 0, best = 0, at = 0;
        int[] radius = new int[m];
        for (int i = 0; i < m; i++) {
            int r = i < right ? Math.min(right - i, radius[2 * center - i]) : 0;
            while (i - r > 0 && i + r + 1 < m
                && ((i - r - 1) % 2 == 0
                    || s.charAt((i - r - 1) / 2) == s.charAt((i + r + 1) / 2)))
                r++;
            radius[i] = r;
            if (i + r > right) {
                center = i;
                right = i + r;
            }
            if (r > best) {
                best = r;
                at = (i - r) / 2;
            }
        }
        return s.substring(at, at + best);
    }
}
```

## Java · 把一整段相同字符当作中心

先将连续相同字符合成一个中心段，再向左右两端扩展。中心落在同字符段内但偏离段中心的回文，在碰到较近边界时便不能再延伸出该段，因此只需考虑整个段及其对称扩展。最坏时间 O(n²)，除返回的字符串外辅助空间 O(1)，连续重字符较多时可以减少重复扩展。

### Java · 对照解

```java
class Solution {
    public String longestPalindrome(String s) {
        int n = s.length(), start = 0, best = 0;
        for (int i = 0; i < n;) {
            int left = i++;
            while (i < n && s.charAt(left) == s.charAt(i))
                ++i;
            int right = i;
            while (left > 0 && right < n && s.charAt(left - 1) == s.charAt(right)) {
                --left;
                ++right;
            }
            if (right - left > best) {
                start = left;
                best = right - left;
            }
        }
        return s.substring(start, start + best);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 5` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
