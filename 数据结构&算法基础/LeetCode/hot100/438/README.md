# 438. 找到字符串中所有字母异位词

Hot 100 · 第 9 题 · 滑动窗口

中等 · 算法 · [原题](https://leetcode.cn/problems/find-all-anagrams-in-a-string/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../3/README.md) · [下一题](../560/README.md)

找出字符串中所有长度等于模式串、且字符可重排成模式串的窗口起点。

**数据范围与要求**　两串各有 1 到 30,000 个小写英文字母。匹配窗口允许重叠，模式串较长时没有合法起点。

Python 3 本次推荐[对照解](variant.py)。与内存击败率最高的版本相比，时间击败率高 1.76 个百分点，内存击败率低 28.08 个百分点。若优先内存，可看[基础解](main.py)。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764027206/) | 66/66 | 22 ms | 94.39% | 19.5 MB | 70.99% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764236571/) | 66/66 | 20 ms | 96.15% | 19.6 MB | 42.91% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764186049/) | 66/66 | 2 ms | 83.88% | 11.1 MB | 98.66% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764236593/) | 66/66 | 3 ms | 81.20% | 11.1 MB | 98.64% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764186097/) | 66/66 | 12 ms | 33.77% | 46.2 MB | 41.78% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764236611/) | 66/66 | 6 ms | 94.43% | 46.1 MB | 55.41% |
| [Java · 第三解](Extended.java) | [官网通过](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764237124/) | 66/66 | 9 ms | 64.55% | 46.2 MB | 36.62% |

</div>

## 固定窗口比较字母频次

用两份计数表分别表示模式串和窗口。每加入一个字符，若当前跨度超过模式串长度，就删除恰好离开的字符。两表相等时记录左端点。

### 手推一例

输入为 `s = "abab"`，`p = "ab"`。

输出 `[0,1,2]`。

长度为 2 的三个窗口依次是 ab、ba、ab，字母频次都相同。窗口可以重叠，所以中间的起点 1 也要保留。

### 为什么成立

每次更新只改变进出窗口的两个字符。窗口尚未填满时计数总和不足，无法误报。填满后各字母数量完全一致即为所求。n、m 分别是文本和模式长度。

时间复杂度为 `O(26n + m)`，辅助空间为 `O(26)`。

### 边界条件

起点可能重叠。例如 abab 和 ab 的三个起点都应保留。模式比文本长时直接返回空表。

### 如何选解法

固定长度的窗口每步只改变两个字母的计数。用缺口总数可以常数时间判断匹配，也可以直接比较两张长度为 26 的表。若扩展到很大的字符集，逐项比较整张表就会变贵。若相同字符反复进出，保留上一轮结果可以少做比较。

### Python 3 · 基础解

```python
class Solution:
    def findAnagrams(self, s: str, p: str) -> list[int]:
        k = len(p)
        if len(s) < k:
            return []
        want = [0] * 26
        window = [0] * 26
        for ch in p:
            want[ord(ch) - 97] += 1
        result = []
        for i, ch in enumerate(s):
            window[ord(ch) - 97] += 1
            if i >= k:
                window[ord(s[i - k]) - 97] -= 1
            if window == want:
                result.append(i - k + 1)
        return result
```

## Python 3 · 让窗口内每种字母的数量都不超标

剩余配额等于模式串的频次减去窗口的频次。加入字符后，只有该字符可能超额，移动左端直到恢复合法。合法窗口的长度一旦等于模式串长度，所有配额就都恰好用尽。时间 O(n+m)，辅助空间 O(26)，不计输出。

### Python 3 · 对照解

```python
class Solution:
    def findAnagrams(self, s: str, p: str) -> list[int]:
        quota = [0] * 26
        for c in p:
            quota[ord(c) - 97] += 1
        size = len(p)
        left = 0
        answer = []
        for i, c in enumerate(s, 1):
            x = ord(c) - 97
            quota[x] -= 1
            while quota[x] < 0:
                quota[ord(s[left]) - 97] += 1
                left += 1
            if i - left == size:
                answer.append(left)
        return answer
```

## C++ 与 Java 的实现细节

固定窗口长度等于模式长度，右端加入和左端移出时只调整受影响字母的差额。缺额为零就记录起点。时间 O(m+n)，固定字符集空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<int> findAnagrams(string s, string p) {
        vector<int> ans;
        int diff[26] = {}, left = p.size();
        for (char c : p) diff[c - 'a']++;
        for (int i = 0; i < s.size(); i++) {
            if (diff[s[i] - 'a']-- > 0) --left;
            if (i >= p.size() && ++diff[s[i - p.size()] - 'a'] > 0) left++;
            if (!left) ans.push_back(i + 1 - p.size());
        }
        return ans;
    }
};
```

## C++ · 用频数上限控制窗口长度

每加入一个字符就扣除一次剩余配额，若该字符超额，则从左端移除字符直至配额恢复非负。窗口内各字母次数都不超过目标，当长度正好等于目标时所有配额必然用尽。左右端都只向右移动，时间 O(m+n)，固定字符集的辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> findAnagrams(string s, string p) {
        int n = s.size(), m = p.size();
        vector<int> answer;
        int left[26] = {};
        for (char c : p)
            left[c - 'a']++;
        int start = 0;
        for (int i = 0; i < n; i++) {
            int c = s[i] - 'a';
            left[c]--;
            while (left[c] < 0)
                left[s[start++] - 'a']++;
            if (i - start + 1 == m) answer.push_back(start);
        }
        return answer;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public List<Integer> findAnagrams(String s, String p) {
        List<Integer> ans = new ArrayList<>();
        int[] diff = new int[26];
        int left = p.length();
        for (int i = 0; i < p.length(); i++) diff[p.charAt(i) - 'a']++;
        for (int i = 0; i < s.length(); i++) {
            if (diff[s.charAt(i) - 'a']-- > 0)
                left--;
            if (i >= p.length() && ++diff[s.charAt(i - p.length()) - 'a'] > 0)
                left++;
            if (left == 0)
                ans.add(i + 1 - p.length());
        }
        return ans;
    }
}
```

## Java · 用频数上限控制窗口长度

每加入一个字符就扣除一次剩余配额，若该字符超额，则从左端移除字符直至配额恢复非负。窗口内各字母次数都不超过目标，当长度正好等于目标时所有配额必然用尽。左右端都只向右移动，时间 O(m+n)，固定字符集的辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public List<Integer> findAnagrams(String s, String p) {
        int n = s.length(), m = p.length();
        List<Integer> answer = new ArrayList<>();
        int[] left = new int[26];
        for (int i = 0; i < m; i++)
            left[p.charAt(i) - 'a']++;
        int start = 0;
        for (int i = 0; i < n; i++) {
            int c = s.charAt(i) - 'a';
            left[c]--;
            while (left[c] < 0)
                left[s.charAt(start++) - 'a']++;
            if (i - start + 1 == m) answer.add(start);
        }
        return answer;
    }
}
```

## Java · 固定窗口内只更新发生变化的字母

分别统计模式串和第一个等长窗口的 26 个小写字母频次。向右移动时，进出字母若相同，整个频次表维持不变，可以沿用前一轮比较结果。否则只更新对应的两个位置，再比较频次表。每个等长窗口都恰好核对一次，连续命中的重叠子串也会全部返回。设字母表大小为 σ，字符串长度为 n 和 m，时间 O(m+σn)，除结果外的空间 O(σ)。本题 σ 固定为 26。

### Java · 第三解

```java
class Solution {
    public List<Integer> findAnagrams(String s, String p) {
        int n = s.length(), m = p.length();
        List<Integer> answer = new ArrayList<>();
        if (m > n) return answer;
        int[] target = new int[26], window = new int[26];
        for (int i = 0; i < m; i++) {
            target[p.charAt(i) - 'a']++;
            window[s.charAt(i) - 'a']++;
        }
        boolean match = Arrays.equals(target, window);
        if (match) answer.add(0);
        for (int i = m; i < n; i++) {
            int enter = s.charAt(i) - 'a', leave = s.charAt(i - m) - 'a';
            if (enter != leave) {
                ++window[enter];
                --window[leave];
                match = Arrays.equals(window, target);
            }
            if (match) answer.add(i - m + 1);
        }
        return answer;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组、Java · 第三解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 42,588 组输入用于[专项测试](../check_small.py)。在 Hot 100 目录运行 `python3 -B check_small.py --only 438` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
