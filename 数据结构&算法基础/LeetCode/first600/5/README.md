# 5. 最长回文子串

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-palindromic-substring/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../4/README.md) · [下一题](../6/README.md)

返回字符串中最长的连续回文子串，若有多个同样长的答案可取其中一个。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764030956/) | 145/145 | 28 ms | 98.78% | 19.1 MB | 75.43% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764166881/) | 145/145 | 2 ms | 98.87% | 10.4 MB | 62.42% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/longest-palindromic-substring/submissions/764166947/) | 145/145 | 6 ms | 95.66% | 43.5 MB | 56.69% |

</div>

## 利用镜像半径跳过已经确认的回文区域

在字符间插入分隔符统一奇偶长度，再用两端互异的哨兵阻止越界。保存最靠右的已知回文段。新中心落在段内时，用镜像中心的半径与距离右边界的较小者作为起始半径。

### 为什么成立

右边界以内的对称部分已经由旧回文保证。镜像半径若完全位于边界内，则下一次比较会失败。否则只需继续检查越过旧右边界的部分。成功扩展的总次数受右边界移动距离限制，失败比较每个中心至多一次。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

变换串的半径等于原串的回文长度，起点为 (中心−半径) 整除 2。分隔符和哨兵必须与输入字母表互斥。

### Python 3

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

## C++ 与 Java 的实现细节

Manacher 算法把偶数位置看作虚拟间隔，奇数位置对应原字符。先复用镜像半径，只比较超出已知右边界的部分。时间 O(n)，辅助空间 O(n)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
