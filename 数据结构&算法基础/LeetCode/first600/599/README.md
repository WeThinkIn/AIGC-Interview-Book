# 599. 两个列表的最小索引总和

简单 · 算法 · [原题](https://leetcode.cn/problems/minimum-index-sum-of-two-lists/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../598/README.md) · [下一题](../600/README.md)

找出两份列表中下标之和最小的全部公共字符串。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minimum-index-sum-of-two-lists/submissions/764149152/) | 137/137 | 4 ms | 90.46% | 19.4 MB | 84.65% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 短表建索引，长表按下标剪枝

记录较短列表中每个字符串的位置，依次检查另一份列表。更小的下标和会重置答案，并列则追加。

### 为什么成立

每个公共项在两表中都唯一，对应唯一的下标和。另一表的当前位置已经大于最优和时，后续即使匹配到下标零也无法追平。

时间复杂度为 `O(m+n) 期望，按题设字符串长度有界`，辅助空间为 `O(min(m,n))`。

### 边界条件

剪枝必须使用严格大于。下标零是有效匹配，用 None 判断缺失。

### Python 3

```python
class Solution:
    def findRestaurant(self, list1, list2):
        if len(list1) > len(list2):
            list1, list2 = list2, list1
        index = {s: i for i, s in enumerate(list1)}
        best = len(list1) + len(list2)
        ans = []
        for j, value in enumerate(list2):
            if j > best:
                break
            i = index.get(value)
            if i is None:
                continue
            if i + j < best:
                best, ans = i + j, [value]
            elif i + j == best:
                ans.append(value)
        return ans
```

## C++ 与 Java 的实现细节

用哈希表保存第一份名单的下标。扫描第二份时计算下标和，遇到更小值就清空候选，平局则追加。下标已经大于最优值时可提前停止。期望时间 O(总字符数)，索引空间与第一份名单规模成正比。

### C++

```cpp
class Solution {
public:
    vector<string> findRestaurant(vector<string>& list1, vector<string>& list2) {
        unordered_map<string_view, int> pos;
        for (int i = 0; i < list1.size(); i++)
            pos.emplace(list1[i], i);
        int best = INT_MAX;
        vector<string> out;
        for (int i = 0; i < list2.size() && i <= best; i++) {
            auto p = pos.find(list2[i]);
            if (p == pos.end()) continue;
            int sum = i + p->second;
            if (sum < best) {
                best = sum;
                out.clear();
            }
            if (sum == best) out.push_back(list2[i]);
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public String[] findRestaurant(String[] list1, String[] list2) {
        Map<String, Integer> pos = new HashMap<>();
        for (int i = 0; i < list1.length; i++)
            pos.put(list1[i], i);
        int best = Integer.MAX_VALUE;
        List<String> out = new ArrayList<>();
        for (int i = 0; i < list2.length && i <= best; i++) {
            Integer j = pos.get(list2[i]);
            if (j == null) continue;
            int sum = i + j;
            if (sum < best) {
                best = sum;
                out.clear();
            }
            if (sum == best) out.add(list2[i]);
        }
        return out.toArray(new String[0]);
    }
}
```

## 本地复核

Python 3 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
