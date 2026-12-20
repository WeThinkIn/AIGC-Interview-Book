# 502. IPO

困难 · 算法 · [原题](https://leetcode.cn/problems/ipo/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../501/README.md) · [下一题](../503/README.md)

最多做 k 个项目，求最终可达到的最大资金。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/ipo/submissions/764052681/) | 40/40 | 117 ms | 91.49% | 43.6 MB | 92.11% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按资金解锁项目，用堆选最高利润

按资金门槛排序，资金增长时把新可行的项目加入大顶堆。每轮优先做其中利润最高的一项。若所有项目最初都可做，直接选最大的 k 项。

### 为什么成立

若某个最优计划先做更小利润的项目，可以用堆顶替换，并在原堆顶的位置补回该项目。替换后的各步资金不会更少，因此后面的项目依旧可做。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

门槛不用从资金里扣掉。可行项目为空或最高利润为零时，继续做也不会解锁更多项目。

### Python 3

```python
from heapq import heappush, heappop, nlargest


class Solution:
    def findMaximizedCapital(self, k, w, profits, capital):
        if max(capital) <= w:
            return w + sum(nlargest(k, profits))
        projects = sorted(zip(capital, profits))
        available = []
        pos = 0
        for _ in range(min(k, len(projects))):
            while pos < len(projects) and projects[pos][0] <= w:
                heappush(available, -projects[pos][1])
                pos += 1
            if not available or not available[0]:
                break
            w -= heappop(available)
        return w
```

## C++ 与 Java 的实现细节

把项目按资本门槛升序排列，所有当前能做的项目按利润放入最大堆。选择最大利润能让下一轮可选集合尽可能大。每个项目最多入堆和出堆各一次，时间 O(n log n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int findMaximizedCapital(int k, int w, vector<int>& profits, vector<int>& capital) {
        vector<pair<int, int>> projects;
        for (int i = 0; i < profits.size(); i++)
            projects.emplace_back(capital[i], profits[i]);
        sort(projects.begin(), projects.end());
        priority_queue<int> q;
        int i = 0;
        while (k-- > 0) {
            while (i < projects.size() && projects[i].first <= w)
                q.push(projects[i++].second);
            if (q.empty() || !q.top()) break;
            w += q.top();
            q.pop();
        }
        return w;
    }
};
```

### Java

```java
class Solution {
    public int findMaximizedCapital(int k, int w, int[] profits, int[] capital) {
        int n = profits.length;
        long[] projects = new long[n];
        for (int i = 0; i < n; i++)
            projects[i] = ((long) capital[i] << 32) | profits[i];
        Arrays.sort(projects);
        PriorityQueue<Integer> q = new PriorityQueue<>(Collections.reverseOrder());
        int i = 0;
        while (k-- > 0) {
            while (i < n && (projects[i] >> 32) <= w)
                q.add((int) projects[i++]);
            if (q.isEmpty() || q.peek() == 0) break;
            w += q.remove();
        }
        return w;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
