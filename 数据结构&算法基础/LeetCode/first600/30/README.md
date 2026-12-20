# 30. 串联所有单词的子串

困难 · 算法 · [原题](https://leetcode.cn/problems/substring-with-concatenation-of-all-words/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../29/README.md) · [下一题](../31/README.md)

在文本中找出所有由给定等长单词恰好各用指定次数拼成的子串起点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/substring-with-concatenation-of-all-words/submissions/764033741/) | 183/183 | 22 ms | 96.21% | 19.9 MB | 11.68% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按单词长度分组滑动

把起点按除以单词长度 w 的余数分组。每组以 w 为步长读取一个词。词不在字典中就清空窗口，某个词超量时就从左侧移除单词直到恢复合法。

### 为什么成立

窗口里每个词的出现次数都不超过目标。窗口含有 k 个单词时，次数总和等于所需总数，所有词的计数便都恰好相等。n 为文本长度，d 为不同词数。每个切片需复制 w 个字符。

时间复杂度为 `期望 O((n+k)w)`，辅助空间为 `O(dw)，不含输出`。

### 边界条件

同一个词可以出现多次。例如文本 aaaaaa 与两个 aa 的合法起点为 0、1、2，只检查对齐到 0 的位置会漏解。

### Python 3

```python
from collections import Counter


class Solution:
    def findSubstring(self, s: str, words: list[str]) -> list[int]:
        size, width = len(words), len(words[0])
        limit = len(s) - size * width
        if limit < 0:
            return []
        target = Counter(words)
        result = []
        for base in range(min(width, limit + 1)):
            used = {}
            left = base
            for pos in range(base, len(s) - width + 1, width):
                word = s[pos : pos + width]
                if word not in target:
                    used.clear()
                    left = pos + width
                    continue
                used[word] = used.get(word, 0) + 1
                while used[word] > target[word]:
                    front = s[left : left + width]
                    used[front] -= 1
                    left += width
                if pos + width - left == size * width:
                    result.append(left)
        return result
```

## C++ 与 Java 的实现细节

把单词映射为编号，按起点对单词长度取模分别扫描。窗口里任一编号都不会超过所需次数，长度达到词数时必为合法拼接。字符串长 n、词长 L、词数 k 时，期望时间 O((n+k)L)，额外空间 O(k+L)。

### C++

```cpp
class Solution {
public:
    vector<int> findSubstring(string s, vector<string>& words) {
        int len = words[0].size(), count = words.size(), n = s.size();
        vector<int> out;
        if (n < count * len) return out;
        unordered_map<string_view, int> id;
        vector<int> need;
        for (auto& w : words) {
            auto [it, added] = id.emplace(w, need.size());
            if (added) need.push_back(0);
            need[it->second]++;
        }
        string_view all(s);
        for (int start = 0; start < len && start + count * len <= n; start++) {
            vector<int> seen(need.size());
            deque<int> window;
            for (int i = start; i + len <= n; i += len) {
                auto it = id.find(all.substr(i, len));
                if (it == id.end()) {
                    while (!window.empty()) {
                        seen[window.front()]--;
                        window.pop_front();
                    }
                    continue;
                }
                int k = it->second;
                seen[k]++;
                window.push_back(k);
                while (seen[k] > need[k]) {
                    seen[window.front()]--;
                    window.pop_front();
                }
                if (window.size() == count) out.push_back(i + len - count * len);
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> findSubstring(String s, String[] words) {
        int len = words[0].length(), count = words.length, n = s.length();
        List<Integer> out = new ArrayList<>();
        if (n < len * count)
            return out;
        Map<String, Integer> id = new HashMap<>();
        int[] need = new int[count];
        for (String w : words) {
            int idx = id.computeIfAbsent(w, key -> id.size());
            need[idx]++;
        }
        for (int start = 0; start < len && start + count * len <= n; start++) {
            int[] seen = new int[id.size()];
            Deque<Integer> window = new ArrayDeque<>();
            for (int i = start; i + len <= n; i += len) {
                Integer k = id.get(s.substring(i, i + len));
                if (k == null) {
                    while (!window.isEmpty()) seen[window.remove()]--;
                    continue;
                }
                seen[k]++;
                window.add(k);
                while (seen[k] > need[k]) seen[window.remove()]--;
                if (window.size() == count)
                    out.add(i + len - count * len);
            }
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
