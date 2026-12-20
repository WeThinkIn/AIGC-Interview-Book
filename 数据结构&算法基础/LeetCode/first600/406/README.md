# 406. 根据身高重建队列

中等 · 算法 · [原题](https://leetcode.cn/problems/queue-reconstruction-by-height/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../405/README.md) · [下一题](../407/README.md)

根据身高和前方不矮于本人者的人数重建队列。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/queue-reconstruction-by-height/submissions/764048135/) | 36/36 | 14 ms | 12.43% | 19.7 MB | 7.59% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/queue-reconstruction-by-height/submissions/764146799/) | 36/36 | 4 ms | 58.74% | 19.5 MB | 44.64% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按身高升序选择第 k+1 个空位

身高从小到大处理，同高者按 k 降序。树状数组记录各位置是否空闲，用二进制提升找到第 k+1 个空位，放入后将该位置减一。

### 为什么成立

已排好的矮个子不计入 k。更高者尚未放置，同高而 k 更大的已站在后面，因此当前人之前的 k 个空位将恰好由符合条件的人填入。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

同高者要先放 k 大的人，否则先占据前方空位会改变后续同高者的计数。

### Python 3 · 基础解

```python
class Solution:
    def reconstructQueue(self, people):
        n = len(people)
        people.sort(key=lambda p: (p[0], -p[1]))
        bit = [i & -i for i in range(n + 1)]
        out = [None] * n
        highest = 1 << (n.bit_length() - 1)
        for person in people:
            k = person[1] + 1
            pos = 0
            step = highest
            while step:
                nxt = pos + step
                if nxt <= n and bit[nxt] < k:
                    k -= bit[nxt]
                    pos = nxt
                step >>= 1
            out[pos] = person
            pos += 1
            while pos <= n:
                bit[pos] -= 1
                pos += pos & -pos
        return out
```

## 按身高递减直接在序列中插入

身高从高到低排序，同高的人按要求的前方人数递增排列。把每个人插到对应下标处。

当前队列中所有人都不比新加入者矮，插入位置就是要求的计数。后来的矮个子不影响已经排好的人，同高者因下标更大也不会插到他们之前。

时间为 O(n²)，辅助空间为 O(n)，含排序临时空间。列表移动在底层批量完成，可能适合本题规模。最坏时间复杂度较高，规模继续扩大时主版树状数组更有优势。

### Python 3 · 对照解

```python
class Solution:
    def reconstructQueue(self, people):
        people.sort(key=lambda p: (-p[0], p[1]))
        ans = []
        for p in people:
            ans.insert(p[1], p)
        return ans
```

## C++ 与 Java 的实现细节

按身高升序、同高 k 降序处理。未填的位置留给不矮于当前的人，找到第 k+1 个空位即可。用树状数组维护空位数并按前缀和二进制定位。时间 O(n log n)，辅助空间 O(n)，会排序输入。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> reconstructQueue(vector<vector<int>>& people) {
        sort(people.begin(), people.end(),
             [](auto& a, auto& b) { return a[0] != b[0] ? a[0] < b[0] : a[1] > b[1]; });
        int n = people.size(), top = 1;
        while (top <= n / 2)
            top *= 2;
        vector<int> bit(n + 1);
        for (int i = 1; i <= n; i++)
            bit[i] = i & -i;
        vector<vector<int>> ans(n);
        for (auto& p : people) {
            int k = p[1], pos = 0;
            for (int d = top; d; d >>= 1)
                if (pos + d <= n && bit[pos + d] <= k) {
                    pos += d;
                    k -= bit[pos];
                }
            ans[pos] = p;
            for (int i = pos + 1; i <= n; i += i & -i)
                bit[i]--;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int[][] reconstructQueue(int[][] people) {
        Arrays.sort(people,
            (a, b) -> a[0] != b[0] ? Integer.compare(a[0], b[0]) : Integer.compare(b[1], a[1]));
        int n = people.length;
        int[] bit = new int[n + 1];
        for (int i = 1; i <= n; i++)
            bit[i] = i & -i;
        int[][] ans = new int[n][];
        for (int[] p : people) {
            int k = p[1], pos = 0;
            for (int d = Integer.highestOneBit(n); d > 0; d >>= 1)
                if (pos + d <= n && bit[pos + d] <= k) {
                    pos += d;
                    k -= bit[pos];
                }
            ans[pos] = p;
            for (int i = pos + 1; i <= n; i += i & -i)
                bit[i]--;
        }
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 65 组、对照解 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
