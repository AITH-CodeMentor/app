CREATE TABLE profiles (owner TEXT NOT NULL, name TEXT NOT NULL, PRIMARY KEY(owner,name));
--> statement-breakpoint
CREATE TABLE conversations (owner TEXT NOT NULL, name TEXT NOT NULL, id TEXT NOT NULL, rev INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(owner,name,id));
