// Independent continuous-time FCFS simulation. Input supplies equilibrium entry rates.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Count = std::uint64_t;

struct Random {
    Count state;
    double uniform() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const Count bits = (state * 2685821657736338717ULL) >> 12;
        return (static_cast<double>(bits) + .5) * 0x1p-52;
    }
    double exponential(double rate) {
        return -std::log(uniform()) / rate;
    }
};

struct Patient {
    int entrance = 0;
    int state = 0;
    int visits_v = 0, visits_f = 0;
    double wait = 0, service = 0;
    bool cohort = false;
    bool trace = false;
    double arrived = 0;
    Count id = 0;
    std::string history;
};

struct Event {
    double at;
    Patient person;
    bool operator<(const Event& other) const { return at > other.at; }
};

struct Episode {
    Count n = 0;
    double nv = 0, nf = 0, wait = 0, service = 0, fees = 0;
    void add(const Patient& p, const std::array<double,2>& price) {
        ++n;
        nv += p.visits_v;
        nf += p.visits_f;
        wait += p.wait;
        service += p.service;
        fees += p.visits_v*price[0] + p.visits_f*price[1];
    }
};

struct Pool {
    std::vector<double> available;
    Count visits = 0;
    double wait = 0, service = 0, busy = 0;
};

int main() {
    Count seed;
    int kv,kf,trace;
    double warm,duration,lam,E,xv,xf,xe;
    std::array<double,2> nu,price;
    std::array<double,6> prob;
    if (!(std::cin >> seed >> warm >> duration >> kv >> kf >> nu[0] >> nu[1]
                >> price[0] >> price[1] >> lam >> E >> xv >> xf >> xe >> trace)) return 2;
    for (double& p : prob) if (!(std::cin >> p)) return 2;
    if (!seed || kv < 1 || kf < 1 || duration <= 0 || lam + E <= 0) return 3;
    Random rng{seed};
    const double end = warm + duration;
    const double potential = lam + E;
    const double infinity = std::numeric_limits<double>::infinity();
    std::array<Pool,2> pools;
    pools[0].available.resize(kv);
    pools[1].available.resize(kf);
    std::priority_queue<Event> events;
    std::array<Episode,4> ep;
    Count population=0, initial_count=0, exit_count=0, potential_count=0, same=0, cross=0, traced=0;
    double ext = rng.exponential(potential);

    auto enter = [&](Patient p, double now) {
        const int j = p.state == 0 ? 0 : 1;
        Pool& pool = pools[j];
        auto first = std::min_element(pool.available.begin(), pool.available.end());
        const double start = std::max(now,*first), waiting = start-now, service = rng.exponential(nu[j]);
        const double finish = start+service;
        *first = finish;
        ++(j==0 ? p.visits_v : p.visits_f);
        p.wait += waiting;
        p.service += service;
        if (p.trace) {
            std::ostringstream s;
            s << p.state << '@' << std::setprecision(12) << now << ',' << start << ',' << finish << '|';
            p.history += s.str();
        }
        if (warm <= now && now < end) {
            ++pool.visits;
            pool.wait += waiting;
            pool.service += service;
        }
        pool.busy += std::max(0.,std::min(finish,end)-std::max(start,warm));
        events.push(Event{finish,std::move(p)});
    };

    while (true) {
        const double completed = events.empty() ? infinity : events.top().at;
        const double next = std::min(ext,completed);
        if (next >= end && population==0) break;
        if (ext < completed) {
            const double t = ext;
            ext += rng.exponential(potential);
            const double choice = potential*rng.uniform();
            if (warm <= t && t < end) ++potential_count;
            int kind = -1;
            if (choice < xv) kind=0;
            else if (choice < xv+xf) kind=1;
            else if (lam <= choice && choice < lam+xe) kind=2;
            if (kind >= 0) {
                Patient p;
                p.entrance=p.state=kind;
                p.arrived=t;
                p.cohort=warm<=t && t<end;
                if (p.cohort) {
                    ++population;
                    p.id=++initial_count;
                    p.trace=trace && traced<48;
                    if (p.trace) ++traced;
                }
                enter(std::move(p),t);
            }
        } else {
            Event event = events.top();
            events.pop();
            Patient p = std::move(event.person);
            const int from = p.state;
            const double draw = rng.uniform();
            const double online = prob[2*from];
            const double offline = prob[2*from+1];
            if (draw < online+offline) {
                p.state = draw < online ? 0 : 1;
                if (warm <= event.at && event.at < end) {
                    if ((from==0)==(p.state==0)) ++same; else ++cross;
                }
                enter(std::move(p),event.at);
            } else {
                if (warm <= event.at && event.at < end) ++exit_count;
                if (p.cohort) {
                    --population;
                    ep[p.entrance].add(p,price);
                    ep[3].add(p,price);
                    if (p.trace) {
                        std::cerr << p.id << '\t' << p.entrance << '\t' << p.history << '\t'
                                  << p.visits_v << '\t' << p.visits_f << '\t'
                                  << p.wait << '\t' << p.service << '\n';
                    }
                }
            }
        }
    }
    if (ep[3].n != initial_count) throw std::runtime_error("Incomplete measured episode cohort");
    std::cout << std::setprecision(17) << potential_count << ',' << initial_count << ',' << exit_count
              << ',' << same << ',' << cross;
    for (const auto& pool : pools)
        std::cout << ',' << pool.visits << ',' << pool.wait << ',' << pool.service << ',' << pool.busy;
    for (const auto& a : ep)
        std::cout << ',' << a.n << ',' << a.nv << ',' << a.nf << ',' << a.wait << ',' << a.service << ',' << a.fees;
    std::cout << '\n';
}
